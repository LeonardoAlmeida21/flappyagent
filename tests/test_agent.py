import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

from agent import evolution
from agent.env import LEVELS, VIEWS, make_env, precise_view
from agent.evaluate import play_games, summarize
from agent.fast import FastGames, FastVecEnv, level_gap, max_pipes, pipes_from_seed, play_fast
from agent.players import load_policy
from agent.exam import take_exam
from agent.runs import (
    RunError, best_entry, champions, load_exam, load_history, load_info, pick_phases, runs_by_technique, save_exam,
    save_info,
)
from agent.train import evaluation_moments, new_model, steady_brain, train


def fixed_rule(observations):
    """The demo rule, on the precise view: flap when 12 pixels below the gap centre."""
    room_below, room_above = observations[:, 3], observations[:, 4]
    return (room_above > room_below + 0.24).astype(int)


def never_flap(observations):
    return np.zeros(len(observations), dtype=int)


class EnvTests(unittest.TestCase):
    def test_observations_are_scaled_and_in_bounds(self):
        for view in VIEWS:
            with self.subTest(view):
                self.check_bounds(make_env("normal", view))

    def check_bounds(self, env):
        rng = np.random.default_rng(0)
        for seed in range(30):
            observation, _ = env.reset(seed=seed)
            done = False
            while not done:
                self.assertEqual(observation.shape, (6,))
                self.assertEqual(observation.dtype, np.float32)
                self.assertTrue(env.observation_space.contains(observation), observation)
                observation, _, terminated, truncated, _ = env.step(int(rng.random() < 0.12))
                done = terminated or truncated
            self.assertTrue(env.observation_space.contains(observation), observation)


    def test_precise_view_measures_the_room_to_each_edge(self):
        # passaro a 300 (24 de altura), abertura de 250 a 360
        seen = precise_view(np.array([300, 10, 200, 250, 360, 176], dtype=np.float32))
        np.testing.assert_allclose(seen, [0, 0.5, 0, 0.36, 0.5, 176 / 300], rtol=1e-6)


class FastGameTests(unittest.TestCase):
    def play_both(self, seed, level, chooser):
        real = make_env(level).unwrapped
        fast = FastGames(np.array([pipes_from_seed(seed)]), np.array([level_gap(level)]))
        seen, _ = real.reset(seed=seed)
        done = False
        while not done:
            np.testing.assert_array_equal(seen, fast.observe()[0])
            action = chooser(seen)
            seen, reward, terminated, truncated, info = real.step(action)
            points, crashed, at_limit = fast.step(np.array([action]))
            self.assertAlmostEqual(points[0], reward, places=9)
            self.assertEqual((crashed[0], at_limit[0]), (terminated, truncated))
            self.assertEqual(fast.score[0], info["score"])
            done = terminated or truncated
        return info["score"]

    def test_fast_games_match_the_real_game_exactly(self):
        rng = np.random.default_rng(0)
        for level in LEVELS:
            for seed in range(60):  # quase sempre bate cedo, de todas as maneiras
                self.play_both(seed, level, lambda seen: int(rng.random() < 0.09))
            for seed in range(20):  # joga bem, com alguns erros, e chega longe
                self.play_both(seed, level, lambda seen: int(seen[0] > (seen[3] + seen[4]) / 2 + rng.integers(-6, 18)))
        full_game = self.play_both(1, "normal", lambda seen: int(seen[0] > (seen[3] + seen[4]) / 2))
        self.assertEqual(full_game, 111)

    def test_fast_evaluation_gives_the_real_scores(self):
        for level in LEVELS:
            real = play_games(fixed_rule, range(40), level)
            self.assertEqual(play_fast(fixed_rule, range(40), level), real)
            self.assertGreater(max(real), 0)

    def test_fast_evaluation_follows_other_rules(self):
        from agent.rules import OTHER_RULES

        self.assertEqual(max_pipes(), 111)
        for changes in OTHER_RULES.values():
            real = play_games(fixed_rule, range(20), "normal", **changes)
            self.assertEqual(play_fast(fixed_rule, range(20), "normal", **changes), real)
            self.assertLessEqual(max(real), max_pipes(make_env("normal", **changes).unwrapped.config))
        faster = make_env("normal", game_speed=16.5).unwrapped.config
        self.assertEqual(max(play_fast(fixed_rule, range(60), "normal", game_speed=16.5)), max_pipes(faster))

    def test_crash_only_points(self):
        envs = FastVecEnv(2, 110, "precisa", seed=0, crash_only=True)
        envs.reset()
        total = np.zeros(2)
        for _ in range(12):  # cai ao chao uma vez
            _, points, done, _ = envs.step(np.zeros(2, dtype=int))
            np.testing.assert_array_equal(points, -done.astype(np.float32))
            total += points
        np.testing.assert_array_equal(total, [-1, -1])

    def test_training_games_restart_and_report_how_they_ended(self):
        envs = FastVecEnv(4, 110, "precisa", seed=0)
        first = envs.reset()
        for _ in range(12):
            seen, _, done, infos = envs.step(np.zeros(4, dtype=int))
        self.assertTrue(done.all())
        self.assertFalse(infos[0]["TimeLimit.truncated"])
        self.assertLess(infos[0]["terminal_observation"][5], 0.1)  # bateu no chao
        np.testing.assert_array_equal(seen[:, :2], first[:, :2])


class EvaluateTests(unittest.TestCase):
    def test_never_flapping_scores_zero(self):
        self.assertEqual(play_games(never_flap, range(5)), [0] * 5)

    def test_fixed_rule_reaches_the_step_limit_and_repeats(self):
        first = play_games(fixed_rule, range(5))
        self.assertEqual(first, [111] * 5)
        self.assertEqual(first, play_games(fixed_rule, range(5)))

    def test_summary(self):
        summary = summarize([0, 2, 4])
        self.assertEqual((summary["mean"], summary["min"], summary["max"]), (2.0, 0, 4))


class TrainTests(unittest.TestCase):
    def test_tiny_training_saves_history_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            run = train("t", timesteps=4096, seed=1, evals=2, runs_dir=Path(folder), eval_games=3)
            history = load_history(run)
            self.assertEqual(history[0]["steps"], 0)
            self.assertGreaterEqual(history[-1]["steps"], 4096)
            for entry in history:
                self.assertTrue((run / entry["checkpoint"]).exists())
            with self.assertRaises(RunError):
                train("t", timesteps=4096, seed=1, evals=2, runs_dir=Path(folder), eval_games=3)

    def test_evaluations_are_denser_at_the_start(self):
        moments = evaluation_moments(1_000_000, 25)
        gaps = [b - a for a, b in zip(moments, moments[1:])]
        self.assertEqual((len(moments), moments[-1]), (25, 1_000_000))
        self.assertEqual(gaps, sorted(gaps))

    def test_missing_run_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(RunError):
            load_history(Path(folder) / "nope")


def fake_history(means):
    return [{"steps": i * 10, "mean": m, "checkpoint": f"{i}.zip"} for i, m in enumerate(means)]


class ComparisonTests(unittest.TestCase):
    def test_groups_one_panel_per_technique_and_draws_the_chart(self):
        from agent.plot import plot_techniques, plot_versions, plt
        from agent.watch import technique_panels

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with self.assertRaises(RunError):
                technique_panels("dificil", folder)
            train("n", 4096, evals=1, runs_dir=folder, eval_games=3)
            options = dict(evals=1, runs_dir=folder, eval_games=3, level="dificil")
            train("x", 4096, from_run="n", **options)
            train("y", 4096, algo="evolucao", **options)
            train("z", 4096, algo="evolucao", seed=2, **options)
            save_info(folder / "z", {**load_info(folder / "z"), "recipe": 1})
            self.assertEqual(runs_by_technique("dificil", folder)["Evolução"], [folder / "y"])
            self.assertEqual(runs_by_technique("dificil", folder, 1), {"Evolução": [folder / "z"]})
            with self.assertRaises(RunError):
                load_exam(folder / "y")
            self.assertEqual(take_exam(folder / "y", games=4), load_exam(folder / "y"))
            panels = technique_panels("dificil", folder)
            self.assertEqual([panel.title for panel in panels], ["PPO", "Evolução"])
            self.assertEqual({panel.game.config.pipe_gap for panel in panels}, {110})
            # Um treino antigo que ganhe no exame continua a ser o campeao.
            save_exam(folder / "z", {**load_exam(folder / "y"), "mean": 112})
            self.assertEqual(champions("dificil", folder)["Evolução"], folder / "z")
            for run in ("x", "z"):
                take_exam(folder / run, games=4)
            self.assertTrue(plot_versions("dificil", folder / "v.png", folder).exists())
            with mock.patch("agent.plot.plt.close"):
                self.assertTrue(plot_techniques("dificil", folder / "c.png", folder).exists())
            axis = plt.gcf().axes[0]
            plt.close("all")
            self.assertGreater(axis.get_xlim()[1], 4)  # mostra as 4 mil decisoes inteiras


class LevelTests(unittest.TestCase):
    def test_other_rules_reach_the_game(self):
        self.assertEqual(make_env("dificil", gravity=3).unwrapped.config.gravity, 3)
        self.assertEqual(play_games(fixed_rule, range(3), "normal", gravity=30), [0] * 3)

    def test_hard_level_only_narrows_the_gap(self):
        normal, hard = make_env().unwrapped.config, make_env("dificil").unwrapped.config
        self.assertEqual((normal.pipe_gap, hard.pipe_gap), (150, 110))
        self.assertEqual((normal.gravity, normal.game_speed), (hard.gravity, hard.game_speed))

    def test_evaluation_uses_the_level(self):
        self.assertLess(max(play_games(fixed_rule, range(5), "dificil")), 111)


class TechniqueTests(unittest.TestCase):
    def test_every_technique_trains_and_loads_back_the_same_player(self):
        one_generation = evolution.POPULATION * evolution.GAMES * evolution.STEPS
        for algo, steps in (("ppo", 16384), ("dqn", 8192), ("evolucao", one_generation)):
            with self.subTest(algo), tempfile.TemporaryDirectory() as folder:
                run = train("t", steps, seed=1, evals=2, runs_dir=Path(folder), eval_games=5, algo=algo, level="dificil")
                last = load_history(run)[-1]
                self.assertEqual(last["steps"], steps)
                scores = play_games(load_policy(run, last), range(1_000_000, 1_000_005), "dificil")
                self.assertEqual(summarize(scores)["mean"], last["mean"])

    def test_dqn_plays_with_the_average_brain_but_keeps_learning_with_the_latest(self):
        import torch

        model = new_model("dqn", 110, "precisa", 0)
        with torch.no_grad():
            for weights in model.q_net_target.parameters():
                weights.fill_(0.25)
        latest = [weights.clone() for weights in model.q_net.parameters()]
        with steady_brain(model):
            self.assertTrue(all((weights == 0.25).all() for weights in model.q_net.parameters()))
        for before, after in zip(latest, model.q_net.parameters()):
            self.assertTrue(torch.equal(before, after))

    def test_continuing_starts_from_the_best_agent(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            first = train("a", 4096, seed=1, evals=1, runs_dir=folder, eval_games=3)
            second = train("b", 4096, seed=2, evals=1, runs_dir=folder, eval_games=3, level="dificil", from_run="a")
            observations = np.random.default_rng(0).uniform(-1, 1, (200, 6)).astype(np.float32)
            before = load_policy(first, best_entry(load_history(first)))(observations)
            after = load_policy(second, load_history(second)[0])(observations)
            np.testing.assert_array_equal(before, after)
            train("old", 4096, evals=1, runs_dir=folder, eval_games=3, view="basica")
            old_eyes = train("d", 4096, evals=1, runs_dir=folder, eval_games=3, from_run="old")
            self.assertEqual(load_info(old_eyes)["view"], "basica")
            with self.assertRaises(RunError):
                train("c", 4096, runs_dir=folder, algo="dqn", from_run="a")
            self.assertFalse((folder / "c").exists())

    def test_every_technique_continues_from_its_own_best_agent(self):
        observations = np.random.default_rng(0).uniform(-1, 1, (200, 6)).astype(np.float32)
        for algo in ("dqn", "evolucao"):
            with self.subTest(algo), tempfile.TemporaryDirectory() as folder:
                options = dict(evals=1, runs_dir=Path(folder), eval_games=3, algo=algo, level="dificil")
                first = train("a", 4096, **options)
                second = train("b", 4096, seed=2, from_run="a", **options)
                before = load_policy(first, best_entry(load_history(first)))(observations)
                after = load_policy(second, load_history(second)[0])(observations)
                np.testing.assert_array_equal(before, after)

    def test_old_dqn_agents_cannot_be_continued(self):
        # Foram treinados com outros pontos e outro tamanho de cerebro.
        with tempfile.TemporaryDirectory() as folder:
            options = dict(evals=1, runs_dir=Path(folder), eval_games=3, algo="dqn")
            old = train("old", 4096, **options)
            save_info(old, {**load_info(old), "recipe": 2})
            with self.assertRaises(RunError):
                train("new", 4096, from_run="old", **options)

    def test_evolution_finds_a_known_target(self):
        rng = np.random.default_rng(0)
        target = rng.normal(size=12)
        species = evolution.Species(12, 20)
        for _ in range(300):
            species.learn(-((species.children(rng) - target) ** 2 * np.logspace(0, 3, 12)).sum(axis=1))
        np.testing.assert_allclose(species.average, target, atol=0.01)

    def test_birds_that_crash_less_are_rated_higher(self):
        # Um passaro que nunca salta e outro que salta quando ha mais espaco acima do que abaixo.
        lazy, sensible = np.zeros((2, evolution.WEIGHTS))
        lazy[-1] = -1
        inputs = sensible[: 6 * evolution.HIDDEN].reshape(6, evolution.HIDDEN)
        inputs[3, 0], inputs[4, 0] = -0.1, 0.1
        sensible[7 * evolution.HIDDEN], sensible[-1] = 1, -0.02
        quality = evolution.pipes_per_crash(np.array([lazy, sensible]), np.random.default_rng(0), "normal", "precisa")
        self.assertLess(quality[0], 0.1)
        self.assertGreater(quality[1], 5)

    def test_a_flock_plays_like_each_bird_alone(self):
        weights = np.random.default_rng(3).normal(size=(4, evolution.WEIGHTS))
        observations = np.random.default_rng(4).uniform(-1, 1, (4, 7, 6)).astype(np.float32)
        together = evolution.flap(weights, observations)
        for i in range(4):
            np.testing.assert_array_equal(together[i], evolution.bird_policy(weights[i])(observations[i]))


class PhaseTests(unittest.TestCase):
    def test_phases_go_from_start_to_best(self):
        phases = pick_phases(fake_history([0, 0, 3, 20, 60, 111, 90]))
        steps = [phase["steps"] for phase in phases]
        self.assertEqual(len(phases), 4)
        self.assertEqual(steps, sorted(steps))
        self.assertEqual((steps[0], phases[-1]["mean"]), (0, 111))
        means = [phase["mean"] for phase in phases]
        self.assertEqual(means, sorted(means))

    def test_phases_when_nothing_improves_or_history_is_short(self):
        self.assertEqual(len(pick_phases(fake_history([0, 0, 0, 0, 0]))), 4)
        self.assertEqual(len(pick_phases(fake_history([0, 5]))), 2)


class WatchTests(unittest.TestCase):
    def test_panels_share_the_same_pipes(self):
        from agent.watch import Show, phase_panels

        with tempfile.TemporaryDirectory() as folder:
            run = train("t", timesteps=4096, seed=1, evals=3, runs_dir=Path(folder), eval_games=3)
            show = Show(phase_panels(run), seed=5)
            try:
                layouts = [[p.bottom_size for p in panel.game.pipes] for panel in show.panels]
                self.assertTrue(all(layout == layouts[0] for layout in layouts))
                for _ in range(3000):  # o limite de um jogo
                    show.advance()
                show.draw()
                self.assertTrue(all(panel.finished for panel in show.panels))
            finally:
                show.close()

    def test_you_play_against_the_agents(self):
        from agent.watch import Show, versus_panels

        with tempfile.TemporaryDirectory() as folder:
            train("t", 4096, evals=1, runs_dir=Path(folder), eval_games=3, algo="evolucao")
            show = Show(versus_panels("normal", Path(folder)), seed=5)
            try:
                you, rival = show.panels
                self.assertEqual((you.title, rival.title), ("Tu", "Evolução"))
                self.assertEqual([p.game.config.pipe_gap for p in show.panels], [150, 150])
                show.advance()
                self.assertEqual((you.game.steps, rival.game.steps), (0, 0))  # espera por ti
                show.flap()
                show.advance()
                self.assertEqual((you.game.steps, rival.game.steps), (1, 1))
                self.assertLess(you.game.bird.velocity_y, 0)  # saltou
                speed = you.game.bird.velocity_y
                show.advance()
                self.assertGreater(you.game.bird.velocity_y, speed)  # so salta uma vez por tecla
                show.draw()
                show.restart(6)
                self.assertTrue(show.waiting)
            finally:
                show.close()

    def test_gif_has_the_right_length_and_no_menu(self):
        from PIL import Image

        from agent.gif import make_gif
        from agent.watch import HEADER, PANEL, phase_panels

        with tempfile.TemporaryDirectory() as folder:
            run = train("t", timesteps=4096, seed=1, evals=1, runs_dir=Path(folder), eval_games=3)
            path = make_gif(phase_panels(run), Path(folder) / "x.gif", seed=5, start=2, frames=6, width=300)
            with Image.open(path) as image:
                self.assertEqual((image.n_frames, image.width), (6, 300))
                self.assertAlmostEqual(image.height / image.width, (HEADER + PANEL[1]) / (2 * PANEL[0] + 24), places=2)


if __name__ == "__main__":
    unittest.main()
