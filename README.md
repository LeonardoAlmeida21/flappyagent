Testing different approaches of reinforcement learning with flappy bird game

## The techniques

- **PPO** - Proximal Policy Optimization
- **DQN** - Deep Q-Network
- **CMA-ES** - Covariance Matrix Adaptation Evolution Strategy (technically evolution, not classic RL, but it was too fun to leave out)

## The results

Played on hard mode (smaller gaps). A perfect game is 111 pipes.

| Technique | First try | Now | Games finished |
|---|---|---|---|
| **PPO** 🏆 | 36 pipes | **105 pipes** | 91% |
| **CMA-ES** | 18 pipes | **98 pipes** | 78% |
| **DQN** | 42 pipes | **88 pipes** | 62% |

Average of 3 agents per technique, 500 brand new games each. The 3 final CMA-ES birds all come from the same champion, so they're basically family.

Nobody is perfect yet, but the birds are getting there 🐤
