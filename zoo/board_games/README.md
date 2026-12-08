# Board-game opponents in LightZero

[简体中文](README_zh.md)

Play against a seeded CPU opponent, train a policy, or evaluate a checkpoint. The examples share four difficulty settings, from `random` through `easy`, `medium`, and `hard`.

```bash
pip install -e '.[board_games]'
```

| Game | Guides | Bot-mode presets | Browser port |
| --- | --- | --- | ---: |
| Xiangqi | [English](chinese_chess/README.md) · [中文](chinese_chess/README_zh.md) | AlphaZero, MuZero, UniZero | 8765 |
| Chess | [English](chess/README.md) · [中文](chess/README_zh.md) | MuZero, UniZero | 8766 |
| Go 9×9 and 19×19 | [English](go/README.md) · [中文](go/README_zh.md) | MuZero, UniZero | 8767 and 8768 |

## Train against a fixed opponent

The agent moves first in bot mode. One environment step includes the agent move and, if play continues, the bot reply. The resulting observation is the next agent decision, with `to_play=-1`. The reward is zero during play and +1, 0, or −1 for a win, draw, or loss. Use `--bot-difficulty` to set the opponent for the whole run. These presets default to `easy`.

```bash
python -m zoo.board_games.chinese_chess.entry.train_bot muzero --seed 0
python -m zoo.board_games.chinese_chess.entry.train_bot unizero --seed 0 \
    --unizero-history --retain-context-activations --mcts-leaf-batch-size 4 \
    --num-simulations 25 --eval-simulations 50
```

- Use `--smoke-test` for a small CPU run that exercises collection, a learner update, and checkpoint writing.
- For MuZero or UniZero, `--replay-ratio` scales updates with the number of collected decisions. `--prioritized-replay` samples by value prediction error with importance weights.
- `--unizero-history` enables history-conditioned learning and replay. The two speed options retain context-head activations and batch leaves within each tree. Concurrent search can change visit counts. Pass the same leaf batch size to the evaluator when reproducing a result. [UniZero history and speed options](../../docs/source/tutorials/algos/unizero_mspacman_10m_zh.md)
- `--init-weights` initializes weights with a fresh optimizer. With Xiangqi MuZero and the UniZero examples, `--checkpoint` also restores the saved iteration and environment-step counters. Use `--resume-buffer-min-transitions` to refill replay before learning resumes.

## Evaluate a checkpoint

Keep the model configuration JSON beside the checkpoint or one directory above it. The evaluator and browser read it to reconstruct the model.

```bash
python -m zoo.board_games.go.entry.evaluate_bot unizero /path/to/checkpoint.pth.tar \
    --board-size 9 --bot-difficulty easy --side black --episodes 24 \
    --seeds 63100 63101 63102 63103 --simulations 50 --device cuda
```

This plays 24 complete games per seed and reports wins, draws, losses, and mean return. Choose Red for Xiangqi, White for chess, and Black for Go to match the training side. With `--side both`, games alternate colors and the evaluator reports a breakdown by side. Fix the opponent, move limit, and search budget when comparing results. Use seeds held out of training and checkpoint selection, and compare several online checkpoints to measure whether an improvement persists.

## Optional warm-start from games

Use `--game chinese_chess`, `--game chess`, `--game go9`, or `--game go19` with the shared pretraining entry. The generator alternates the teacher's color.

```bash
python -m zoo.board_games.entry.pretrain_from_bot --game go9 generate data/go9/teacher.jsonl \
    --teacher hard --opponent easy --games 800 --seed 11000
python -m zoo.board_games.entry.pretrain_from_bot --game go9 train \
    data/go9/teacher.jsonl data/go9/warmup_unizero/checkpoint.pth.tar \
    --algorithm unizero --device cuda
python -m zoo.board_games.go.entry.train_bot unizero --board-size 9 --bot-difficulty easy \
    --init-weights data/go9/warmup_unizero/checkpoint.pth.tar
```

Each JSONL row describes a complete game from the standard opening. It contains `actions` in physical move order using LightZero action IDs, `teacher_color` (1 for the first side or −1 for the second), and `outcome` from the teacher's perspective (1, 0, or −1). An optional `teacher_actions` list supplies a policy target for each teacher turn. The actual moves remain the world-model inputs. The loader checks the moves and final result against the game rules. Label warm-start results with their initialization when reporting them.
