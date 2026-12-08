# Go 9×9 and 19×19

[简体中文](README_zh.md) · [Board-game guide](../README.md)

## Background and references

The two board sizes share play, training, and evaluation commands. The environment uses the Minigo rules shipped with PettingZoo for captures, suicide prevention, simple ko, and passes. [Minigo](https://github.com/tensorflow/minigo) · [PettingZoo Go](https://pettingzoo.farama.org/environments/classic/go/)

## LightZero environment

Observations contain eight positions in two stone planes each and one turn plane. Go has 82 actions on 9×9 and 362 on 19×19, with pass as the last action. Two consecutive passes or the move limit ends the game. Area scoring counts stones and surrounded empty points, with 7.5 komi for White. The default limits are 162 and 722 plies. In bot mode Black is the agent, with one step per agent move and reply and a reward at game end.

## Bot difficulty

| Difficulty | Move selection |
| --- | --- |
| `random` | Uniform legal action, including pass |
| `easy` | Random placements on 65% of turns. Other turns prioritize captures and liberties. |
| `medium` | Compares candidate moves by captures and liberties on each turn |
| `hard` | Looks ahead on up to eight candidates and penalizes immediate counter-captures |

## Play against a bot

```bash
pip install -e '.[board_games]'
python -m zoo.board_games.go.entry.play_web --board-size 9
```

Open `http://127.0.0.1:8767` for 9×9. Use `--board-size 19` and open `http://127.0.0.1:8768` for 19×19. Choose an opponent and select Black or White. Click an intersection to play or click **停一手** to pass. The move record uses GTP coordinates. Pass `--checkpoint unizero=/path/to/checkpoint.pth.tar` or `--checkpoint muzero=/path/to/checkpoint.pth.tar` to load a model for the selected board size.

## Bot-mode training and evaluation

Both algorithms support either size and train against the easy bot by default. Use matching board sizes for training, evaluation, and checkpoint loading. Add `--smoke-test` for a CPU collection, learner, and checkpoint check.

```bash
python -m zoo.board_games.go.entry.train_bot muzero --board-size 9
python -m zoo.board_games.go.entry.train_bot unizero --board-size 19 --max-env-step 500000
python -m zoo.board_games.go.entry.evaluate_bot unizero /path/to/checkpoint.pth.tar \
    --board-size 19 --bot-difficulty easy --side black --episodes 24 \
    --seeds 63100 63101 63102 63103 --simulations 50 --device cuda
```

Use `--side black` to evaluate the first side or `--side both` to alternate colors. The shared pretraining entry accepts `--game go9` and `--game go19`. [Replay, resuming, and teacher games](../README.md)

## Initial results

These final checkpoints trained from scratch for about 500k agent decisions. Each played Black against the easy bot with 50 simulations per move and 24 games on each of four held-out seeds. The 9×9 UniZero run used a leaf batch size of four.

| Board | Algorithm | W / D / L |
| --- | --- | ---: |
| 9×9 | MuZero | 0 / 0 / 96 |
| 9×9 | UniZero | 2 / 0 / 94 |
| 19×19 | MuZero | 0 / 0 / 96 |

A teacher-warm-started 9×9 MuZero run used about 2M online decisions. In the same 24 held-out games as Black against the easy bot with 10 simulations per move, the checkpoint selected on in-training results scored **24 wins, 0 draws, and 0 losses**. Its final checkpoint scored **16 wins, 0 draws, and 8 losses**.
