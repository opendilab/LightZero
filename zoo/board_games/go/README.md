# Go 9×9 and 19×19

[简体中文](README_zh.md) · [Installation, training and evaluation](../README.md)

Select the board size with `go9` or `go19` in the shared commands. In the browser, click an intersection to play or use the pass button.

```bash
python -m zoo.board_games.entry.play_web go9
python -m zoo.board_games.entry.play_web go19
```

The PettingZoo rules handle captures, suicide prevention and simple ko. Observations use eight positions in two stone planes each and one turn plane. There are 82 or 362 actions, with pass last. Two passes or the move limit ends the game. Area scoring gives White 7.5 komi. The default move limits are 162 and 722 plies.

| Bot | Move selection |
| --- | --- |
| `random` | Uniform legal action, including pass |
| `easy` | 65% random placements. Other turns prioritize captures and liberties. |
| `medium` | Ranks moves by captures and liberties |
| `hard` | Looks ahead on up to eight candidates and accounts for counter-captures |

The agent plays Black in bot mode. Use `--side black` for matching evaluation and use a checkpoint trained on the selected board size. [PettingZoo Go](https://pettingzoo.farama.org/environments/classic/go/)
