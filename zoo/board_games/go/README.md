# Go 9×9 and 19×19

Install the board-game dependencies from the repository root.

```bash
pip install -e '.[board_games]'
```

Go uses the Minigo rules shipped with PettingZoo. The environment supports captures, suicide prevention, simple ko, and consecutive passes. After two passes or the move limit, the area score counts stones and empty regions bordered by one color and applies 7.5 points of komi to White. The default move limit is twice the number of intersections. [Minigo](https://github.com/tensorflow/minigo) · [PettingZoo](https://github.com/Farama-Foundation/PettingZoo)

The action space contains 82 actions for 9×9 and 362 for 19×19, with pass as the last action. Observations contain eight positions in two stone planes each and one turn plane. Choose the size independently for each environment or command.

| Difficulty | Move selection |
| --- | --- |
| `random` | Uniform legal action, including pass |
| `easy` | Random placements on 65% of turns. On other turns it prioritizes captures and liberties. |
| `medium` | Uses the capture and liberty evaluation on each turn |
| `hard` | Looks ahead on up to eight candidates and penalizes immediate counter-captures |

## Train and evaluate

```bash
python -m zoo.board_games.go.entry.train_bot muzero --board-size 9 --bot-difficulty easy
python -m zoo.board_games.go.entry.train_bot unizero --board-size 19 \
    --bot-difficulty easy --max-env-step 500000 --eval-interval-envsteps 20000
python -m zoo.board_games.go.entry.evaluate_bot unizero /path/to/checkpoint.pth.tar \
    --board-size 19 --bot-difficulty easy --episodes 100 --seeds 21000 21001 21002 --side both
```

Either algorithm accepts either size. The evaluator uses the same board size as training and reports wins, draws, losses, and mean return. Add `--smoke-test` to the training command for a CPU startup and learner update check.

Use `--replay-ratio 0.04` to scale learner updates with the number of collected decisions when game lengths vary. This option replaces `--update-per-collect` for that run.

Use `--game go9` or `--game go19` with the shared pretraining entry. Train and evaluate each size with its own checkpoint. [Warm-start and evaluation guide](../README.md)

## Play in the browser

```bash
python -m zoo.board_games.go.entry.play_web --board-size 9 \
    --checkpoint muzero=/path/to/go9/muzero.pth.tar \
    --checkpoint unizero=/path/to/go9/unizero.pth.tar
```

Open `http://127.0.0.1:8767` for 9×9 or use `--board-size 19` and open `http://127.0.0.1:8768`. Choose a Bot or a checkpoint for the selected size, then select Black or White. Click an intersection to place a stone or click **停一手** to pass. The move record uses GTP coordinates.
