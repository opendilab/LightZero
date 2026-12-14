# 9×9 和 19×19 围棋

[English](README.md) · [安装、训练与评估](../README_zh.md)

用 `go9` 或 `go19` 选择棋盘大小。网页可点击交叉点落子或选择停着。

```bash
python -m zoo.board_games.entry.play_web go9
python -m zoo.board_games.entry.play_web go19
```

环境使用 PettingZoo 的提子、禁自杀和简单劫规则。观测包含最近八个局面，每个局面有黑白两层，另有一层标记行棋方。两种棋盘分别有 82 和 362 个动作，最后一个为停着。连续两次停着或达到着法上限后数子，白方贴 7.5。默认着法上限为 162 和 722。

| Bot | 着法选择 |
| --- | --- |
| `random` | 均匀随机选合法动作，包含停着 |
| `easy` | 65% 的回合随机落子，其余回合优先提子和保气 |
| `medium` | 按提子和气数对候选着法排序 |
| `hard` | 最多向前查看八个候选，并考虑对手反提 |

固定 Bot 训练时智能体执黑。使用对应棋盘大小的权重和 `--side black` 复评。[PettingZoo 围棋](https://pettingzoo.farama.org/environments/classic/go/)
