# Board games

[简体中文](README_zh.md)

Run the examples from the repository root after installing LightZero.

```bash
python -m pip install -e .
```

| Game | CLI argument | Bot-mode algorithms | Browser port |
| --- | --- | --- | ---: |
| [Chinese chess](chinese_chess/README.md) | `chinese_chess` | AlphaZero, MuZero, UniZero | 8765 |
| [International chess](chess/README.md) | `chess` | MuZero, UniZero | 8766 |
| [Go 9×9](go/README.md) | `go9` | MuZero, UniZero | 8767 |
| [Go 19×19](go/README.md) | `go19` | MuZero, UniZero | 8768 |

## Play, train and evaluate

```bash
python -m zoo.board_games.entry.play_web go9
python -m zoo.board_games.entry.train_bot go9 unizero --smoke-test --exp-name runs/go9-smoke
python -m zoo.board_games.entry.evaluate_bot go9 unizero runs/go9-smoke/ckpt/iteration_1.pth.tar \
    --side black --episodes 2 --seeds 63100 --simulations 2 --max-plies 12
```

Open the localhost URL printed by `play_web`. You can select either side and play a built-in bot at `random`, `easy`, `medium`, or `hard`. Pass `--checkpoint unizero=runs/go9-smoke/ckpt/iteration_1.pth.tar` or the equivalent MuZero option to add a model opponent.

Bot-mode training defaults to a fixed `easy` opponent. Each step includes the agent move and the bot reply when play continues. The next observation is the agent's turn with `to_play=-1`. Rewards are zero during play and +1, 0, or −1 at game end. The CPU smoke test exercises collection, a learner update and checkpoint writing.

For longer training, run `train_bot go9 unizero --seed 0 --max-env-step 500000`.

Use a checkpoint from the matching game and keep `board_game_model.json` or `xiangqi_model.json` alongside its `ckpt/` directory. Evaluation reports wins, draws, losses and mean return. `--side both` alternates colors. For comparisons, fix the opponent, side, move limit and search budget, and use seeds held out of training and checkpoint selection.

- `--unizero-history` enables history-conditioned learning and replay. `--retain-context-activations` and `--mcts-leaf-batch-size` control the compute and memory trade-off. Use the same leaf batch size in evaluation. [UniZero options](../../docs/source/tutorials/algos/unizero_mspacman_10m_zh.md)
- `--init-weights` starts with trained weights and a fresh optimizer. Xiangqi MuZero and UniZero can restore training counters with `--checkpoint` and refill replay with `--resume-buffer-min-transitions`.

## Held-out results

The following final checkpoints trained from scratch for about 500k agent decisions with seed 0. Evaluation used the `easy` bot, the training side, 50 simulations per move and 24 games per seed across 63100–63103. UniZero used a leaf batch size of four.

| Game | MuZero W / D / L | UniZero W / D / L |
| --- | ---: | ---: |
| Chinese chess | 0 / 0 / 96 | 0 / 0 / 96 |
| International chess | 0 / 11 / 85 | 0 / 16 / 80 |
| Go 9×9 | 0 / 0 / 96 | 2 / 0 / 94 |
| Go 19×19 | 0 / 0 / 96 | — |

## Initialize from bot games

```bash
python -m zoo.board_games.entry.pretrain_from_bot --game go9 generate data/go9/teacher.jsonl
python -m zoo.board_games.entry.pretrain_from_bot --game go9 train \
    data/go9/teacher.jsonl runs/go9-warmup/model.pth.tar --algorithm unizero
```

Pass the resulting checkpoint to `train_bot --init-weights`. Each JSONL row contains a complete game's `actions` in LightZero action IDs, `teacher_color` (1 for the first side or −1 for the second), and `outcome` from the teacher's perspective. Optional `teacher_actions` supply policy targets at teacher turns. The loader checks moves and outcomes against the rules.
