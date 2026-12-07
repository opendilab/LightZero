# Bot-mode board-game benchmarks

Install from the repository root with `pip install -e '.[board_games]'`. The built-in opponents run on CPU and expose `random`, `easy`, `medium`, and `hard`. Training and the browser use the same difficulty settings. Each game guide describes the rules, training commands, and browser controls.

| Game | Guide | Browser port |
| --- | --- | --- |
| Xiangqi | [English](chinese_chess/README.md) · [中文](chinese_chess/README_zh.md) | 8765 |
| Chess | [Chess](chess/README.md) | 8766 |
| Go 9×9 and 19×19 | [Go](go/README.md) | 8767 and 8768 |

## Warm-start and train

Use `--game chinese_chess`, `--game chess`, `--game go9`, or `--game go19` for the shared pretraining entry. The generator alternates the teacher's color. Start with these commands for 9×9 Go.

```bash
python -m zoo.board_games.entry.pretrain_from_bot --game go9 generate data/go9/teacher.jsonl \
    --teacher hard --opponent easy --games 800 --seed 11000
python -m zoo.board_games.entry.pretrain_from_bot --game go9 train \
    data/go9/teacher.jsonl data/go9/warmup_unizero/checkpoint.pth.tar \
    --algorithm unizero --device cuda
python -m zoo.board_games.go.entry.train_bot unizero --board-size 9 --bot-difficulty easy \
    --init-weights data/go9/warmup_unizero/checkpoint.pth.tar
```

Use `--algorithm muzero` in the second command and change `unizero` to `muzero` in the third command to run MuZero. `--init-weights` copies the model to the learner and target network and starts a fresh optimizer. `--checkpoint` loads learner state. The UniZero segment trainer also restores its saved iteration and environment-step counters.

The JSONL format accepts complete standard-opening games. Each line has `actions` in physical ply order using the game's LightZero action encoding, `teacher_color` (`1` for the first side or `-1` for the second), and `outcome` from the teacher's perspective (`1`, `0`, or `-1`). An optional `teacher_actions` list supplies one policy target per teacher turn. The model learns the actual moves as world-model inputs and the supplied teacher moves as policy targets. The loader checks legality and the final result against the environment rules.

## Evaluate a checkpoint

Keep the small model configuration JSON beside the checkpoint or above its `ckpt/` directory. It records the training architecture and lets the evaluator and browser load the same model.

```bash
python -m zoo.board_games.go.entry.evaluate_bot unizero data/go9/warmup_unizero/checkpoint.pth.tar \
    --board-size 9 --bot-difficulty easy --side both --episodes 24 \
    --seeds 21000 21001 21002 21003 --simulations 25 --device cuda
```

The evaluator plays 24 full games per seed, alternating colors. It reports wins, draws, losses and mean return, with separate results for each color. Keep the difficulty, simulation budget, and move limit fixed when comparing checkpoints. Use seeds held out of training and checkpoint selection. Compare more than one checkpoint if you want to measure whether the online run sustains its win rate.
