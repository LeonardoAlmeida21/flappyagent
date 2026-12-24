Testing different approaches of reinforcement learning with flappy bird game

![Three birds playing the same pipes: PPO, DQN and CMA-ES](runs/birds.gif)

## The techniques

- **PPO** - Proximal Policy Optimization
- **DQN** - Deep Q-Network
- **CMA-ES** - Covariance Matrix Adaptation Evolution Strategy (technically evolution, not classic RL, but it was too fun to leave out)

## The results

A perfect game is 111 pipes. On normal mode all three play perfect games, every time. So I made the gaps smaller.

**Hard mode**

| Technique | First try | Now | Games finished |
|---|---|---|---|
| **PPO** 🏆 | 36 pipes | **107 pipes** | 94% |
| **CMA-ES** | 18 pipes | **98 pipes** | 78% |
| **DQN** | 42 pipes | **91 pipes** | 66% |

**Impossible mode** (even smaller gaps)

| Technique | Pipes |
|---|---|
| **PPO** 🏆 | 17 |
| **DQN** | 12 |
| **CMA-ES** | 7 |

Nobody finished a single game here. The birds only see the next pipe, and with that the best possible average is about 86. Long way to go 😅

Average of 3 agents per technique, 500 brand new games each. The 3 hard mode CMA-ES birds all come from the same champion, so they're basically family.

**What if the rules change?** I made gravity 10% stronger without telling the birds. PPO went from finishing 95% of its games to 0%, and CMA-ES from 79% to 0%. DQN still finished 53%. So the last bird in the hard mode table is the most flexible one.

## Try it

You need Python 3.12.

```
git clone https://github.com/LeonardoAlmeida21/flappyagent.git
cd flappyagent
pip install -r game/requirements.txt
```

Watch the three champions:

```
python -m agent.watch --compare dificil
```

Play against them (SPACE to jump, good luck):

```
python -m agent.watch --play normal
```

The levels are `normal`, `dificil` (hard) and `impossivel` (impossible). Everything else is in [agent/README.md](agent/README.md), in Portuguese.

The game itself is based on [LeonMarqs/Flappy-bird-python](https://github.com/LeonMarqs/Flappy-bird-python).
