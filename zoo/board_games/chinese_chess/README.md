# Chinese Chess (Xiangqi)

[简体中文](README_zh.md) · [Board-game guide](../README.md)

## Background

This environment trains and evaluates policies from the standard opening. A fixed bot difficulty and seed make checkpoint evaluations repeatable. The same rules support single-move self-play for AlphaZero search and browser play.

## Open-source references

Pikafish, Fairy-Stockfish, and XiangQi Wizard Light informed the bot's iterative deepening, search budgets, and move ordering. LightZero uses local Python rules to generate legal moves and adjudicate games. The built-in bots run on the CPU. [Pikafish](https://github.com/official-pikafish/Pikafish) · [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish) · [XiangQi Wizard Light](https://github.com/xqbase/xqwlight)

## LightZero environment

| Component | Behavior |
| --- | --- |
| Board and rules | The 10×9 board handles horse-leg and elephant-eye blocking, cannon screens, palaces, river restrictions, and facing generals. Move generation filters out self-check. |
| Observation | The default shape is `(57, 10, 9)), with four frames of both sides' piece planes and one turn plane. Black's view and moves rotate by 180°. With `channel_last=True`, the shape is `(10, 9, 57)`. |
| Actions | `Discrete(2086)`. The `action_mask` identifies legal actions. Action IDs, physical moves, and ICCS coordinates map to each other. |
| Game end | Checkmate, stalemate, or a captured general loses the game. Threefold repetition, 60 moves without a capture, or the move limit draws the game. Tournament rules adjudicate long checks and chases separately. |

In `play_with_bot_mode`, the agent plays Red and moves first. One step applies the agent move and, if the game continues, the opponent reply. The observation has `to_play=-1`. The UniZero preset advances its time index once per agent decision. Intermediate rewards are zero. The agent receives +1, 0, or −1 at the end. A game allows up to 500 physical moves, or 250 agent decisions. Random replies can lead to different next observations for the same agent move.

In `self_play_mode`, each step plays one physical move and `to_play` identifies the current player. `simulate_action` returns a copy of the next position. Terminal human opponents use `eval_mode` with `agent_vs_human=True`.

```python
from zoo.board_games.chinese_chess.envs.chinese_chess_env import ChineseChessEnv

env = ChineseChessEnv(dict(battle_mode='play_with_bot_mode', bot_difficulty='easy'))
env.seed(0)
obs = env.reset()
transition = env.step(env.legal_actions[0])
```

The rules, action encoding, and environment interface live in `envs/xiangqi.py`, `envs/action_encoding.py`, and `envs/chinese_chess_env.py`.

## Bot difficulty

| Difficulty | Move selection |
| --- | --- |
| `random` | Uniform legal move |
| `easy` | 65% random moves. Other turns use a one-ply material and position search with a 128-node budget. |
| `medium` | Iterative-deepening alpha–beta through two plies with a 600-node budget |
| `hard` | Iterative-deepening alpha–beta through three plies with a 2,400-node budget |

At the node limit, the bot uses the move from the last completed search. The game seed controls random moves and ties. Set the difficulty with `--bot-difficulty` in training or `bot_difficulty` in the environment configuration.

## Play against a bot

Install the dependencies and start the browser app from the repository root.

```bash
pip install -e '.[board_games]'
python -m zoo.board_games.chinese_chess.entry.play_web
```

Open `http://127.0.0.1:8765`, choose an opponent, and select Red or Black. Pass `--checkpoint muzero=/path/to/checkpoint.pth.tar` or `--checkpoint unizero=/path/to/checkpoint.pth.tar` to add a trained model. Each checkpoint adds one menu option. Use `--device cuda` for GPU inference.

For a terminal game as Red against the random bot, enter ICCS moves such as `h9g7` or type `q` to quit.

```bash
python -m zoo.board_games.chinese_chess.entry.chinese_chess_random_bot_human --seed 0
```

These terminal model opponents play Red with 200 simulations per move by default. Use `--num-res-blocks` and `--num-channels` for custom model sizes.

```bash
python -m zoo.board_games.chinese_chess.entry.chinese_chess_alphazero_bot_human /path/to/az.pth.tar
python -m zoo.board_games.chinese_chess.entry.chinese_chess_muzero_bot_human /path/to/mz.pth.tar
```

## Bot-mode training and evaluation

All three presets default to the easy bot. AlphaZero searches with the game rules. MuZero and UniZero search with a learned model. Pass `--bot-difficulty random` for a random-opponent baseline.

Before running AlphaZero for the first time, build CTree for your current Python from the repository root.

```bash
python -m pip install pybind11
az_ctree=lzero/mcts/ctree/ctree_alphazero
cmake -S "$az_ctree" -B "$az_ctree/build" \
    -DPython3_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$az_ctree/build" --parallel
```

```bash
python -m zoo.board_games.chinese_chess.entry.train_bot alphazero
python -m zoo.board_games.chinese_chess.entry.train_bot muzero
python -m zoo.board_games.chinese_chess.entry.train_bot unizero
```

| Setting | AlphaZero | MuZero | UniZero |
| --- | ---: | ---: | ---: |
| Collector and evaluator environments | 8 and 4 | 8 and 4 | 8 and 4 |
| Default simulations per move | 50 | 50 | 25 |

Use `--smoke-test` for a CPU collection, learner, and checkpoint check. Set the budget and seeds with `--max-env-step`, `--seed`, and `--eval-seed`. Set collection simulations with `--num-simulations`. UniZero accepts a separate `--eval-simulations` budget. Set the output folder with `--exp-name`. Keep `xiangqi_model.json` alongside `ckpt/` so the evaluator and browser can load the model architecture. [Replay, resuming, and teacher games](../README.md)

The evaluator plays 24 games per held-out seed and reports wins, draws, losses, and mean return. Fix the side, opponent, move limit, and simulations for comparisons. `--side red` matches training. `--side both` alternates colors. To evaluate UniZero, change the algorithm argument to `unizero` and pass its leaf batch size. The existing `evaluate_random_bot` entry supports the AlphaZero random-opponent baseline.

```bash
python -m zoo.board_games.chinese_chess.entry.evaluate_bot muzero /path/to/checkpoint.pth.tar \
    --bot-difficulty easy --side red --episodes 24 --simulations 50 \
    --seeds 63100 63101 63102 63103 --device cuda
```

## Initial results

### Training from scratch

Training uses seed 0. The updated and curriculum configurations enable prioritized replay. Curriculum runs train against the random bot for about 100k steps, then restore their own online checkpoint and train against the easy bot through 500k steps in total. Each checkpoint plays Red against the easy bot with a 500-ply limit and 50 simulations per move. UniZero uses a leaf batch size of four. Evaluation plays 24 games on each of the held-out seeds 63100–63103. Training steps count agent decisions.

| Algorithm | Configuration | Training steps | W / D / L |
| --- | --- | ---: | ---: |
| MuZero | Reference `4fe496a2` | 500,008 | 0 / 0 / 96 |
| MuZero | Updated `e3f9e176` | 253,470 | 0 / 1 / 95 |
| MuZero | Updated `e3f9e176` | 500,024 | 0 / 0 / 96 |
| MuZero | Random-bot curriculum `4c82c43f` | 500,227 | 0 / 2 / 94 |
| UniZero | Reference `4fe496a2` | 500,017 | 0 / 0 / 96 |
| UniZero | Updated `e3f9e176` | 256,585 | 0 / 2 / 94 |
| UniZero | Updated `e3f9e176` | 500,191 | 0 / 0 / 96 |
| UniZero | Random-bot curriculum `4c82c43f` | 500,041 | 0 / 1 / 95 |

### Teacher-game warm start

UniZero trained for about 300k online decisions after initialization from teacher games. It scored **14 wins, 0 draws, and 10 losses** as Red against the easy bot. The evaluation used 12 simulations per move and 12 games on each of the held-out seeds 7102 and 7103.
