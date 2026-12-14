# Chinese chess (Xiangqi)

[简体中文](README_zh.md) · [Installation, training and evaluation](../README.md)

Use `chinese_chess` in the shared commands. The browser accepts Red or Black and records moves in ICCS notation.

```bash
python -m zoo.board_games.entry.play_web chinese_chess
python -m zoo.board_games.entry.train_bot chinese_chess muzero --smoke-test
```

The environment provides a `(57, 10, 9)` observation and a legal-action mask over 2,086 action IDs. Black's observations and actions are rotated to the current player's perspective. In fixed-bot training the agent plays Red, with up to 500 plies or 250 agent decisions per game. Use `--side red` for matched evaluation. Set `battle_mode='self_play_mode'` for one move per step.

| Bot | Move selection |
| --- | --- |
| `random` | Uniform legal move |
| `easy` | 65% random moves and one-ply search with a 128-node budget on other turns |
| `medium` | Search through two plies with a 600-node budget |
| `hard` | Search through three plies with a 2,400-node budget |

## AlphaZero and terminal play

Build the AlphaZero C++ tree with CMake and the active Python interpreter before using the `alphazero` preset.

```bash
python -m pip install pybind11
az_ctree=lzero/mcts/ctree/ctree_alphazero
cmake -S "$az_ctree" -B "$az_ctree/build" \
    -DPython3_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$az_ctree/build" --parallel
python -m zoo.board_games.entry.train_bot chinese_chess alphazero --smoke-test
```

The [terminal commands](entry/) include random, AlphaZero and MuZero opponents. They accept ICCS moves such as `h9g7` and `q` to quit.

## Curriculum check

With training seed 0 and prioritized replay, both algorithms trained for roughly 100k decisions against the random bot and then switched to the easy bot until 500k. With the [shared held-out protocol](../README.md#held-out-results), MuZero returned 0 wins, 2 draws and 94 losses, and UniZero returned 0 wins, 1 draw and 95 losses.
