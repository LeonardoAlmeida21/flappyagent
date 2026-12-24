# Safe Adaptive Flappy Bird - Game Layer

Esta pasta contem uma versao refatorada do jogo original para servir como base de agentes.

## O que mudou

- O loop Pygame interativo foi separado de uma API Gymnasium.
- `FlappyBirdEnv` expoe `reset()`, `step(action)`, `render()` e `close()`.
- O ambiente pode correr sem janela para treino.
- `SafetyShield` ja pode filtrar acoes inseguras antes de chegarem ao ambiente.
- Os assets originais ficam em `assets/`.

## Comandos uteis

Executar o smoke test:

```powershell
& "..\venv\Scripts\python.exe" -m game.smoke_test
```

Abrir menu visual com modo humano e demo de agente:

```powershell
& "..\venv\Scripts\python.exe" -m game.play
```

Abrir diretamente o modo humano:

```powershell
& "..\venv\Scripts\python.exe" -m game.play --mode human
```

Abrir diretamente uma demo simples de agente:

```powershell
& "..\venv\Scripts\python.exe" -m game.play --mode agent-demo
```

## Proximo passo

Criar `train.py` e `evaluate.py` usando Stable Baselines3 PPO, mantendo esta camada de jogo sem dependencias diretas do treino.
