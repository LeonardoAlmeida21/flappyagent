"""Treina um agente e guarda uma copia dele em varias fases."""
from __future__ import annotations

import argparse
import copy
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback

from .env import LEVELS
from .evaluate import EVAL_SEED_START, Policy, model_policy, summarize
from .evolution import evolve
from .fast import FastVecEnv, level_gap, play_fast
from .players import LIBRARY
from .runs import ALGOS, RUNS_DIR, RunError, best_entry, load_history, load_info, save_history, save_info

RECIPE = 4  # muda quando a forma de treinar muda, para nao misturar treinos diferentes
# Quanto cada tecnica precisa. A evolucao precisa de muitas mais decisoes, mas sao muito mais rapidas.
DECISIONS = {"ppo": 20_000_000, "dqn": 5_000_000, "evolucao": 1_500_000_000}


def evaluation_moments(timesteps: int, evals: int) -> list[int]:
    """Mais juntos no inicio, que e quando o agente muda mais depressa."""
    return [round(timesteps * (i / evals) ** 2) for i in range(1, evals + 1)]


class Recorder:
    """Joga partidas de avaliacao e guarda o agente e os resultados."""

    def __init__(self, run_dir: Path, timesteps: int, evals: int, games: int, level: str, view: str) -> None:
        self.run_dir = run_dir
        self.moments = evaluation_moments(timesteps, evals)
        self.seeds = range(EVAL_SEED_START, EVAL_SEED_START + games)
        self.level = level
        self.view = view
        self.history: list[dict] = []
        self.started = time.time()

    def due(self, steps: int) -> bool:
        return bool(self.moments) and steps >= self.moments[0]

    def record(self, steps: int, policy: Policy, save: Callable[[Path], None], suffix: str) -> None:
        summary = summarize(play_fast(policy, self.seeds, self.level, self.view))
        checkpoint = f"agent_{steps:09d}{suffix}"
        save(self.run_dir / checkpoint)
        seconds = round(time.time() - self.started)
        self.history.append({"steps": steps, **summary, "seconds": seconds, "checkpoint": checkpoint})
        save_history(self.run_dir, self.history)
        self.moments = [moment for moment in self.moments if moment > steps]
        print(
            f"{steps:>10} decisoes | media {summary['mean']:6.1f} tubos"
            f" | pior {summary['min']:>3} | melhor {summary['max']:>3} | {seconds:5}s",
            flush=True,
        )


@contextmanager
def steady_brain(model):
    """No DQN, joga e guarda a media dos ultimos ajustes, que oscila muito menos do que o ultimo."""
    if not isinstance(model, DQN):
        yield
        return
    latest = copy.deepcopy(model.q_net.state_dict())
    model.q_net.load_state_dict(model.q_net_target.state_dict())
    try:
        yield
    finally:
        model.q_net.load_state_dict(latest)


class EvaluateAndSave(BaseCallback):
    """Liga o Recorder aos treinos da biblioteca (PPO e DQN)."""

    def __init__(self, recorder: Recorder) -> None:
        super().__init__()
        self.recorder = recorder

    def _record(self) -> None:
        with steady_brain(self.model):
            self.recorder.record(self.num_timesteps, model_policy(self.model), self.model.save, ".zip")

    def _on_training_start(self) -> None:
        self._record()

    def _on_rollout_start(self) -> None:
        # Aqui o agente acabou de ser ajustado com as jogadas anteriores.
        if self.recorder.due(self.num_timesteps):
            self._record()

    def _on_training_end(self) -> None:
        if self.recorder.history[-1]["steps"] != self.num_timesteps:
            self._record()

    def _on_step(self) -> bool:
        return True


def shrinking(start: float, share: float, power: int = 1):
    """Ajustes cada vez mais pequenos, ate `share` do inicial, para o agente assentar no fim.

    Com `power` maior, encolhem mais depressa no inicio.
    """
    return lambda remaining: start * max(remaining**power, share)


def new_model(algo: str, gap: int, view: str, seed: int, champion=None):
    """Um agente novo. Com `champion`, comeca com o cerebro dele e faz ajustes mais pequenos."""
    fine = champion is not None
    if algo == "ppo":
        # Tres camadas de neuronios ReLU acertam muito melhor nas bordas do que duas de tanh.
        brain = champion.policy_kwargs if fine else {"net_arch": [128, 128, 128], "activation_fn": torch.nn.ReLU}
        return PPO(
            "MlpPolicy", FastVecEnv(64, gap, view, seed), policy_kwargs=brain,
            n_steps=256, batch_size=2048 if fine else 1024, n_epochs=10,
            learning_rate=shrinking(3e-4 if fine else 1e-3, 0.03, power=2), gamma=0.99,
            target_kl=0.02,  # trava mudancas bruscas, que faziam o agente desaprender seed=seed, device="cpu",
        )
    # Com os pontos do jogo, saltar ou nao vale quase o mesmo e a diferenca perde-se no ruido.
    # Contando so as batidas, o que sobra e exatamente essa diferenca.
    envs = FastVecEnv(64, gap, view, seed, crash_only=True)
    return DQN(
        "MlpPolicy", envs, policy_kwargs=champion.policy_kwargs if fine else {"net_arch": [128, 128, 128]},
        learning_rate=shrinking(3e-4 if fine else 1e-3, 0.02), buffer_size=4_000_000,
        learning_starts=5_000, batch_size=1024, gamma=0.97, train_freq=1, gradient_steps=4,
        tau=0.01, target_update_interval=64,
        # Saltar ao acaso metade das vezes acaba logo no teto, por isso explora pouco e por pouco tempo.
        exploration_initial_eps=0.01 if fine else 0.3, exploration_final_eps=0.01, exploration_fraction=0.1,
        seed=seed, device="cpu",
    )


def starting_checkpoint(run_dir: Path, algo: str) -> Path:
    """O melhor agente de outro treino, para continuar a partir dele."""
    entry, info = best_entry(load_history(run_dir)), load_info(run_dir)
    if info["algo"] != algo:
        raise RunError("So da para continuar um treino com a mesma tecnica.")
    if algo == "dqn" and info["recipe"] < 3:
        raise RunError("Os treinos DQN antigos usavam outros pontos e nao dao para continuar. Treina um novo.")
    return run_dir / entry["checkpoint"]


def train(
    name: str,
    timesteps: int | None = None,
    seed: int = 1,
    evals: int = 25,
    runs_dir: Path = RUNS_DIR,
    eval_games: int = 1000,
    algo: str = "ppo",
    level: str = "normal",
    from_run: str | None = None,
    view: str = "precisa",
) -> Path:
    timesteps = timesteps or DECISIONS[algo]
    run_dir = Path(runs_dir) / name
    if run_dir.exists():
        raise RunError(f"Ja existe um treino chamado '{name}'. Escolhe outro nome com --name.")
    start = starting_checkpoint(Path(runs_dir) / from_run, algo) if from_run else None
    # Quem continua um treino tem de ver o jogo da mesma maneira.
    if from_run:
        view = load_info(Path(runs_dir) / from_run)["view"]
    run_dir.mkdir(parents=True)
    save_info(
        run_dir,
        {
            "algo": algo, "level": level, "view": view, "recipe": RECIPE,
            "seed": seed, "timesteps": timesteps, "from_run": from_run,
        },
    )

    torch.set_num_threads(1)  # numa rede tao pequena, mais threads so atrasam
    recorder = Recorder(run_dir, timesteps, evals, eval_games, level, view)
    if algo == "evolucao":
        evolve(recorder, timesteps, seed, level, view, np.load(start)["weights"] if start else None)
        return run_dir

    champion = LIBRARY[algo].load(start, device="cpu") if start else None
    model = new_model(algo, level_gap(level), view, seed, champion)
    if champion:
        model.policy.load_state_dict(champion.policy.state_dict())
    model.learn(timesteps, callback=EvaluateAndSave(recorder))
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina um agente do Flappy Bird.")
    parser.add_argument("--name", required=True, help="nome do treino (pasta dentro de runs/)")
    parser.add_argument("--algo", choices=list(ALGOS), default="ppo", help="tecnica de treino")
    parser.add_argument("--level", choices=list(LEVELS), default="normal", help="nivel do jogo")
    parser.add_argument("--from-run", help="continua a partir do melhor agente deste treino")
    parser.add_argument("--timesteps", type=int, help="numero de decisoes (cada tecnica tem o seu habitual)")
    parser.add_argument("--seed", type=int, default=1, help="outro numero da outro treino")
    parser.add_argument("--evals", type=int, default=25, help="quantas vezes avaliar e guardar")
    args = parser.parse_args()
    try:
        run_dir = train(
            args.name, args.timesteps, args.seed, args.evals,
            algo=args.algo, level=args.level, from_run=args.from_run,
        )
    except RunError as error:
        sys.exit(str(error))
    print(f"Treino guardado em {run_dir}")


if __name__ == "__main__":
    main()
