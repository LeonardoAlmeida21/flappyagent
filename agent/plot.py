"""Desenha a evolucao de um ou mais treinos: tubos passados ao longo do treino."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .env import LEVELS
from .runs import ALGOS, RUNS_DIR, RunError, load_exam, load_history, runs_by_technique

FIXED_RULE = 111  # a regra fixa da demo, que e tambem o maximo por jogo
BLUE, OTHERS = "#257de0", "#b4b4b4"
STYLES = {  # as versoes continuadas ficam com a cor da tecnica, a tracejado
    "PPO continuado": (BLUE, (0, (5, 2))),
    "PPO": (BLUE, "-"),
    "DQN continuado": ("#f47230", (0, (5, 2))),
    "DQN": ("#f47230", "-"),
    "Evolução continuado": ("#00b894", (0, (5, 2))),
    "Evolução": ("#00b894", "-"),
}
VERSIONS = [(1, "Primeira versão", "#b4b4b4"), (2, "Melhorada", "#a9cdf5"), (3, "Treino longo", "#5b9fe8"),
            (4, "Cérebro mais fundo", "#14508f")]
INK, SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"


def _millions(decisions: float) -> str:
    return f"{decisions / 1e6:,.0f} M".replace(",", " ")


def _axes(title: str):
    figure, axis = plt.subplots(figsize=(9, 5), dpi=150)
    axis.axhline(FIXED_RULE, color=SECONDARY, linewidth=1, linestyle=(0, (4, 4)))
    axis.annotate(
        "Máximo por jogo (111)", (1, FIXED_RULE), xycoords=("axes fraction", "data"),
        xytext=(0, 6), textcoords="offset points", ha="right", color=SECONDARY, fontsize=9,
    )
    axis.set_title(title, loc="left", color=INK, fontsize=13, weight="bold", pad=14)
    axis.set_xlabel("Decisões de treino (milhares)", color=SECONDARY)
    axis.set_ylabel("Média de tubos por jogo", color=SECONDARY)
    axis.set_ylim(0, 122)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=SECONDARY, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    return figure, axis


def _curve(run) -> tuple[np.ndarray, np.ndarray]:
    history = load_history(run)
    return np.array([e["steps"] / 1000 for e in history]), np.array([e["mean"] for e in history])


def _save(figure, output: Path, from_zero: bool = True) -> Path:
    if from_zero:
        figure.axes[0].set_xlim(left=0)  # so depois das linhas, senao o eixo deixa de se ajustar
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)
    return Path(output)


def plot(names: list[str], output: Path, runs_dir: Path = RUNS_DIR) -> Path:
    """O primeiro treino fica em destaque; os outros servem de comparacao."""
    curves = [_curve(Path(runs_dir) / name) for name in names]
    figure, axis = _axes("O agente a aprender: tubos passados por jogo")
    for i in reversed(range(len(names))):
        axis.plot(
            *curves[i], label=names[0] if i == 0 else "outros treinos" if i == 1 else None,
            linewidth=2, color=OTHERS if i else BLUE,
            marker="o", markersize=5, markeredgecolor="white", markeredgewidth=0.8, zorder=2 if i else 3,
        )
    if len(names) > 1:
        handles, labels = axis.get_legend_handles_labels()
        axis.legend(handles[::-1], labels[::-1], loc="lower right", frameon=False, labelcolor=SECONDARY)
    return _save(figure, output)


def plot_techniques(level: str, output: Path, runs_dir: Path = RUNS_DIR) -> Path:
    """Uma linha grossa por tecnica (media dos treinos) e linhas finas para cada treino."""
    groups = runs_by_technique(level, runs_dir)
    figure, axis = _axes(f"Nível {level.replace('dificil', 'difícil')}: que técnica aprende melhor?")
    for name, runs in groups.items():
        colour, dash = STYLES[name]
        curves = [_curve(run) for run in runs]
        # Cada tecnica usa um numero de decisoes diferente, por isso compara-se o progresso.
        curves = [(100 * x / x[-1], y, x[-1] * 1000) for x, y in curves]
        progress = np.linspace(0, 100, 200)
        average = np.mean([np.interp(progress, x, y) for x, y, _ in curves], axis=0)
        for x, y, _ in curves:
            axis.plot(x, y, color=colour, linewidth=0.8, alpha=0.3, linestyle=dash)
        label = f"{name} ({_millions(curves[0][2])} de decisões)"
        axis.plot(progress, average, color=colour, linewidth=2.2, linestyle=dash, label=label, zorder=3)
    axis.set_xlabel("Progresso do treino (%)", color=SECONDARY)
    axis.legend(
        loc="lower right", facecolor="white", edgecolor="none", framealpha=0.9, labelcolor=SECONDARY,
        title="Média dos treinos (finas: cada treino)", title_fontproperties={"size": 9}, alignment="left",
    ).get_title().set_color(SECONDARY)
    return _save(figure, output)


def plot_versions(level: str, output: Path, runs_dir: Path = RUNS_DIR) -> Path:
    """Exame final de cada tecnica, receita a receita. Barra = media, pontos = cada treino."""
    figure, axis = _axes(f"Nível {level.replace('dificil', 'difícil')}: cada técnica, versão a versão")
    drawn = set()
    for side, (recipe, label, colour) in enumerate(VERSIONS):
        try:
            groups = runs_by_technique(level, runs_dir, recipe)
        except RunError:
            continue
        for i, name in enumerate(ALGOS.values()):
            # Se ha treinos do zero e continuados, mostra os que sairam melhor.
            options = [groups[key] for key in (name, f"{name} continuado") if key in groups]
            if not options:
                continue
            means = max(([load_exam(run)["mean"] for run in runs] for runs in options), key=np.mean)
            x = i + (side - 1.5) * 0.23
            axis.bar(x, np.mean(means), width=0.21, color=colour, label=None if label in drawn else label)
            drawn.add(label)
            axis.plot(np.linspace(x - 0.06, x + 0.06, len(means)), means, "o", color=INK, markersize=4.5,
                      markeredgecolor="white", markeredgewidth=0.8)
            axis.annotate(f"{np.mean(means):.0f}", (x, max(means)), xytext=(0, 7), textcoords="offset points",
                          ha="center", color=INK, fontsize=11, weight="bold",
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    axis.set_xticks(range(len(ALGOS)), ALGOS.values())
    axis.set_xlabel("Barra: média dos treinos. Pontos: cada treino.", color=SECONDARY, fontsize=9)
    axis.set_ylabel("Média de tubos em 500 jogos novos", color=SECONDARY)
    axis.set_ylim(0, 128)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=4, frameon=False, labelcolor=SECONDARY)
    axis.set_xlim(-0.55, len(ALGOS) - 0.45)
    return _save(figure, output, from_zero=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Desenha o grafico da evolucao.")
    parser.add_argument("--names", nargs="+", default=["treino-1"], help="treinos a mostrar; o primeiro em destaque")
    parser.add_argument("--compare", choices=list(LEVELS), help="compara as tecnicas treinadas neste nivel")
    parser.add_argument("--versions", choices=list(LEVELS), help="compara as varias versoes de cada tecnica neste nivel")
    parser.add_argument("--output", type=Path, help="ficheiro da imagem")
    args = parser.parse_args()
    try:
        if args.versions:
            path = plot_versions(args.versions, args.output or RUNS_DIR / f"versoes-{args.versions}.png")
        elif args.compare:
            path = plot_techniques(args.compare, args.output or RUNS_DIR / f"comparacao-{args.compare}.png")
        else:
            path = plot(args.names, args.output or RUNS_DIR / "evolucao.png")
        print(f"Grafico guardado em {path}")
    except RunError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
