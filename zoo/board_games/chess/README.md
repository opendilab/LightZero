# International chess

[简体中文](README_zh.md) · [Installation, training and evaluation](../README.md)

Use `chess` in the shared commands. The browser supports either side and all four promotion choices.

```bash
python -m zoo.board_games.entry.play_web chess
```

The environment uses python-chess rules and the 4,672-action PettingZoo encoding. MuZero and UniZero use `(20, 8, 8)` observations and a legal action mask. White plays as the agent in bot mode. The default limit is 512 plies. The [AlphaZero self-play preset](config/chess_alphazero_sp_mode_config.py) uses channels-last observations.

| Bot | Move selection |
| --- | --- |
| `random` | Uniform legal move |
| `easy` | 65% random moves and one-ply search with a 128-node budget on other turns |
| `medium` | Search through two plies with a 600-node budget |
| `hard` | Search through three plies with a 2,400-node budget |

For bot-mode evaluation, use `--side white` to match training. [python-chess](https://github.com/niklasf/python-chess) · [PettingZoo chess](https://pettingzoo.farama.org/environments/classic/chess/)
