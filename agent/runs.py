"""Le e escreve os resultados de cada treino, em runs/<nome>/."""
from __future__ import annotations

import json
import os
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
HISTORY = "history.json"
INFO = "info.json"
EXAM = "exam.json"
ALGOS = {"ppo": "PPO", "dqn": "DQN", "evolucao": "Evolução"}
TECHNIQUES = ["PPO continuado", "PPO", "DQN continuado", "DQN", "Evolução continuado", "Evolução"]


class RunError(Exception):
    """Problema com um treino que o utilizador pode resolver."""


def _write(path: Path, content) -> None:
    # Escreve ao lado e troca, para o ficheiro nunca ficar a meio.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def save_history(run_dir: Path, history: list[dict]) -> None:
    _write(run_dir / HISTORY, history)


def save_info(run_dir: Path, info: dict) -> None:
    _write(run_dir / INFO, info)


def save_exam(run_dir: Path, exam: dict) -> None:
    _write(run_dir / EXAM, exam)


def load_exam(run_dir: Path) -> dict:
    path = Path(run_dir) / EXAM
    if not path.exists():
        name = Path(run_dir).name
        raise RunError(f"O treino '{name}' ainda nao fez o exame. Corre primeiro: python -m agent.exam --names {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_info(run_dir: Path) -> dict:
    """Tecnica, nivel e visao de um treino."""
    first_runs = {"algo": "ppo", "level": "normal", "view": "basica", "recipe": 1, "from_run": None}
    path = Path(run_dir) / INFO
    return {**first_runs, **(json.loads(path.read_text(encoding="utf-8")) if path.exists() else {})}


def load_history(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / HISTORY
    if not path.exists():
        raise RunError(f"Nao ha nenhum treino em '{run_dir}'. Corre primeiro: python -m agent.train --name <nome>")
    return json.loads(path.read_text(encoding="utf-8"))


def best_entry(history: list[dict]) -> dict:
    """A melhor avaliacao; em caso de empate, a primeira."""
    return max(history, key=lambda entry: (entry["mean"], -entry["steps"]))


def pick_phases(history: list[dict]) -> list[dict]:
    """Ate quatro fases por ordem de treino, da primeira a melhor.

    As duas do meio sao as mais proximas de 5% e 35% da melhoria total,
    porque a pontuacao sobe devagar no inicio e depressa no fim.
    """
    if len(history) <= 4:
        return list(history)
    best = best_entry(history)
    if best["mean"] <= history[0]["mean"]:
        last = len(history) - 1
        return [history[round(last * i / 3)] for i in range(4)]

    start, end = 0, history.index(best)
    gain = best["mean"] - history[0]["mean"]
    chosen = {start, end}
    for share in (0.05, 0.35):
        target = history[0]["mean"] + share * gain
        between = [i for i in range(start + 1, end) if i not in chosen]
        if between:
            chosen.add(min(between, key=lambda i: abs(history[i]["mean"] - target)))
    # Se a subida foi brusca, completa com as avaliacoes mais proximas do fim.
    for i in [*range(end - 1, start, -1), *range(end + 1, len(history))]:
        if len(chosen) == 4:
            break
        chosen.add(i)
    return [history[i] for i in sorted(chosen)]


def runs_by_technique(level: str, runs_dir: Path = RUNS_DIR, recipe: int | None = None) -> dict[str, list[Path]]:
    """Os treinos de um nivel, agrupados por tecnica e pela ordem de TECHNIQUES.

    Sem `recipe`, usa a receita mais recente de cada tecnica.
    """
    found = [path.parent for path in sorted(Path(runs_dir).glob(f"*/{HISTORY}"))]
    found = [(run_dir, info) for run_dir in found if (info := load_info(run_dir))["level"] == level]
    if not found:
        raise RunError(f"Ainda nao ha treinos no nivel '{level}'.")
    latest: dict[str, int] = {}
    for _, info in found:
        latest[info["algo"]] = max(info["recipe"], latest.get(info["algo"], 0))
    groups: dict[str, list[Path]] = {}
    for run_dir, info in found:
        if info["recipe"] == (recipe or latest[info["algo"]]):
            groups.setdefault(technique(info), []).append(run_dir)
    return {name: groups[name] for name in TECHNIQUES if name in groups}


def champions(level: str, runs_dir: Path = RUNS_DIR) -> dict[str, Path]:
    """O melhor treino de cada tecnica, de todas as receitas.

    Conta o exame, em que todos jogam os mesmos jogos novos. Assim um treino novo so passa a
    campeao se for mesmo melhor. Sem exames, escolhe entre os da receita mais recente.
    """
    best = {}
    for algo, name in ALGOS.items():
        runs = [path.parent for path in sorted(Path(runs_dir).glob(f"*/{HISTORY}"))]
        runs = [run for run in runs if (info := load_info(run))["level"] == level and info["algo"] == algo]
        examined = [run for run in runs if (run / EXAM).exists()]
        if examined:
            best[name] = max(examined, key=lambda run: load_exam(run)["mean"])
        elif runs:
            recipe = max(load_info(run)["recipe"] for run in runs)
            runs = [run for run in runs if load_info(run)["recipe"] == recipe]
            best[name] = max(runs, key=lambda run: best_entry(load_history(run))["mean"])
    if not best:
        raise RunError(f"Ainda nao ha treinos no nivel '{level}'.")
    return best


def technique(info: dict) -> str:
    return ALGOS[info["algo"]] + (" continuado" if info.get("from_run") else "")
