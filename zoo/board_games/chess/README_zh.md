# 国际象棋

[English](README.md) · [棋类总览](../README_zh.md)

## 背景与开源参考

国际象棋环境适合从标准开局对固定 Bot 训练和复测。规则由 python-chess 执行，动作采用 PettingZoo 的 4,672 个标签。内置搜索参考了 UCI 棋力限制的设计，使用共享的限节点 Alpha–Beta 搜索。 [python-chess](https://github.com/niklasf/python-chess) · [PettingZoo Chess](https://pettingzoo.farama.org/environments/classic/chess/) · [Stockfish](https://github.com/official-stockfish/Stockfish)

## LightZero 适配

白方为玩家 1，黑方为玩家 2。MuZero 和 UniZero 使用 `(20, 8, 8)` 观测和合法动作掩码。已有 AlphaZero 配置使用通道在后的布局。Bot-mode 一步包括智能体着法和 Bot 应答，智能体执白先走。终局使用规则结果，默认到 512 个物理着法时判和。

## Bot 难度

| 难度 | 走棋策略 |
| --- | --- |
| `random` | 均匀采样合法着法 |
| `easy` | 65% 的回合随机走棋，其余回合做一步子力和位置评估 |
| `medium` | 迭代加深 Alpha–Beta 搜索，最多两步、600 个节点 |
| `hard` | 迭代加深 Alpha–Beta 搜索，最多三步、2,400 个节点 |

## 人机对弈

```bash
pip install -e '.[board_games]'
python -m zoo.board_games.chess.entry.play_web
```

打开 `http://127.0.0.1:8766`，选择对手和执棋颜色。执黑时棋盘会翻转，兵到达底线时可以在四种升变棋子中选择。启动时传入 `--checkpoint muzero=/path/to/checkpoint.pth.tar` 或 `--checkpoint unizero=/path/to/checkpoint.pth.tar` 可添加模型对手。

## Bot-mode 训练与评估

训练默认对初级 Bot。可加 `--smoke-test` 在 CPU 上快速检查采样、学习更新和保存。

```bash
python -m zoo.board_games.chess.entry.train_bot muzero
python -m zoo.board_games.chess.entry.train_bot unizero --max-env-step 500000
python -m zoo.board_games.chess.entry.evaluate_bot muzero /path/to/checkpoint.pth.tar \
    --bot-difficulty easy --side white --episodes 24 --seeds 63100 63101 63102 63103 \
    --simulations 50 --device cuda
```

用 `--side white` 复现训练时的执棋颜色，用 `--side both` 交替执白和执黑。评估 UniZero 权重时把算法参数改为 `unizero`。 [回放、续训和教师棋谱说明](../README_zh.md) · [AlphaZero 自博弈配置](config/chess_alphazero_sp_mode_config.py)

## 初步结果

教师棋谱热启动的 MuZero 在约 2M 智能体决策后，执白对初级 Bot，用 2 个留出种子各评估 12 局，每步搜索 8 次，成绩为 **0 胜、3 和、21 负**。
