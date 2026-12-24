# O agente que aprende a jogar

Agentes que comecam sem saber jogar Flappy Bird e aprendem com a experiencia.
Corre estes comandos na pasta principal do projeto.

## Ver

Quatro fases do mesmo agente lado a lado:

```powershell
.\venv\Scripts\python.exe -m agent.watch --name treino-1
```

O melhor agente de cada tecnica, no nivel dificil:

```powershell
.\venv\Scripts\python.exe -m agent.watch --compare dificil
```

## Jogar contra eles

Tu e os tres campeoes, com os mesmos tubos. ESPACO para saltar:

```powershell
.\venv\Scripts\python.exe -m agent.watch --play normal
```

## Treinar

```powershell
.\venv\Scripts\python.exe -m agent.train --name o-meu-treino --algo ppo --level dificil --timesteps 500000
```

| Opcao | Para que serve |
|---|---|
| `--name` | Nome do treino; tem de ser novo |
| `--algo` | `ppo`, `dqn` ou `evolucao` |
| `--level` | `normal` (abertura de 150), `dificil` (110) ou `impossivel` (90) |
| `--from-run` | Afina o melhor agente de outro treino da mesma tecnica, com ajustes mais pequenos |
| `--timesteps` | Numero de decisoes; sem isto, usa o habitual de cada tecnica (20 M, 5 M e 1500 M) |
| `--seed` | Outro numero da outro treino |
| `--evals` | Quantas copias guardar pelo caminho (25 se nao disseres nada) |

## Examinar

O melhor agente de um treino em 500 jogos novos:

```powershell
.\venv\Scripts\python.exe -m agent.exam --names melhorado-ppo-1
```

## Mudar as regras

Poe os campeoes a jogar com outra gravidade, velocidade, etc., sem os voltar a treinar:

```powershell
.\venv\Scripts\python.exe -m agent.rules --level dificil
```

## Graficos e GIF

```powershell
.\venv\Scripts\python.exe -m agent.plot --names treino-1 treino-2 treino-3
```

```powershell
.\venv\Scripts\python.exe -m agent.plot --compare dificil
```

```powershell
.\venv\Scripts\python.exe -m agent.plot --versions dificil
```

```powershell
.\venv\Scripts\python.exe -m agent.gif --level dificil
```

## Testes

```powershell
.\venv\Scripts\python.exe -m unittest tests.test_agent
```

## Os ficheiros

| Ficheiro | O que faz |
|---|---|
| `env.py` | Da ao agente os 6 numeros do jogo e define os niveis |
| `train.py` | Treina com qualquer das tecnicas e guarda copias do agente |
| `evolution.py` | A tecnica de evolucao (CMA-ES), escrita de raiz |
| `fast.py` | Simulador rapido para treinar e avaliar (1000 jogos), com as mesmas regras do jogo |
| `exam.py` | Exame final em 500 jogos novos |
| `evaluate.py` | Joga partidas no jogo verdadeiro e conta os tubos |
| `players.py` | Carrega um agente guardado |
| `runs.py` | Le e escreve os resultados em `runs/` |
| `plot.py` | Desenha os graficos |
| `watch.py` | Mostra os agentes a jogar, ou poe-te a jogar contra eles |
| `rules.py` | Testa os campeoes com regras que nunca viram |
| `gif.py` | Grava o GIF do README |

## Os treinos guardados

- `treino-*`: nivel normal, PPO.
- `dificil-*`: nivel dificil, primeira versao de cada tecnica.
- `melhorado-*`: nivel dificil, versao melhorada de cada tecnica.
- `longo-*`: nivel dificil, treino longo. O PPO continua os `melhorado-ppo-*`, a evolucao continua o
  `melhorado-evolucao-3` e o DQN comecou do zero com outra forma de contar pontos (so as batidas).
- `afinado-dqn-*`: continua os `longo-dqn-*` com ajustes mais pequenos. Nao melhorou: o melhor de cada um
  e a copia de onde partiu.
- `profundo-ppo-*` e `final-ppo-*`: nivel dificil, cerebro de tres camadas; os `final` afinam os `profundo`.
- `memoria-dqn-*`: nivel dificil, cerebro de tres camadas e uma memoria dez vezes maior, para nao esquecer erros antigos.
- `facil-*`: nivel normal, as tres tecnicas.
- `impossivel-*`: nivel impossivel. Quem so ve o proximo tubo nao passa dos 86,5 de media.
  Na evolucao, `impossivel-evolucao-*` continua o campeao do nivel dificil e `impossivel-evolucao-zero-*` comecou do zero, com melhor resultado.
- `experiencias/`: treinos que nao resultaram.

`agent.watch --compare` mostra o treino de cada tecnica com o melhor exame, de todas as versoes.

O jogo em si esta em `game/` e nao foi alterado. O escudo de seguranca (`game/safety.py`) nao e usado.
