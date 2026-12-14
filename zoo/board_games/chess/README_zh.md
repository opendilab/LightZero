# 国际象棋

[English](README.md) · [安装、训练与评估](../README_zh.md)

通用命令的棋种参数为 `chess`。网页支持执白或执黑，并提供四种升变选项。

```bash
python -m zoo.board_games.entry.play_web chess
```

环境使用 python-chess 棋规和 PettingZoo 的 4,672 动作编码。MuZero 和 UniZero 的观测为 `(20, 8, 8)`，同时提供合法动作掩码。固定 Bot 训练时智能体执白，默认最多 512 个单方着法。[AlphaZero 自博弈配置](config/chess_alphazero_sp_mode_config.py)使用通道在末尾的观测。

| Bot | 着法选择 |
| --- | --- |
| `random` | 均匀随机选合法着法 |
| `easy` | 65% 的回合随机走棋，其余回合搜索 1 层，最多 128 个节点 |
| `medium` | 搜索至 2 层，最多 600 个节点 |
| `hard` | 搜索至 3 层，最多 2,400 个节点 |

复评时用 `--side white` 保持与训练一致。[python-chess](https://github.com/niklasf/python-chess) · [PettingZoo 国际象棋](https://pettingzoo.farama.org/environments/classic/chess/)
