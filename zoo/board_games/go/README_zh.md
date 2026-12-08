# 9×9 和 19×19 围棋

[English](README.md) · [棋类总览](../README_zh.md)

## 背景与开源参考

大小两种棋盘共享同一套对弈、训练和评估入口。环境用 PettingZoo 中的 Minigo 规则处理提子、禁入点、单劫和停一手。 [Minigo](https://github.com/tensorflow/minigo) · [PettingZoo Go](https://pettingzoo.farama.org/environments/classic/go/)

## LightZero 适配

观测包含最近 8 个局面的黑白棋子平面和 1 个行棋方平面。动作空间分别是 82 和 362，最后一个动作表示停一手。双方连续停一手或到达步数上限时，用子数与围住的空点计算面积，白方贴 7.5 目。默认物理着法上限分别是 162 和 722。Bot-mode 下智能体执黑先走，一步包括智能体和对手各走一次，棋局结束时返回终局奖励。

## Bot 难度

| 难度 | 走棋策略 |
| --- | --- |
| `random` | 均匀采样合法动作，包括停一手 |
| `easy` | 65% 的回合随机落子，其余回合优先考虑提子和气 |
| `medium` | 每回合用提子和气来比较候选着法 |
| `hard` | 对最多 8 个候选着法向前搜索，降低会立即被反提的走法优先级 |

## 人机对弈

```bash
pip install -e '.[board_games]'
python -m zoo.board_games.go.entry.play_web --board-size 9
```

打开 `http://127.0.0.1:8767`。使用 `--board-size 19` 时打开 `http://127.0.0.1:8768`。选 Bot 或模型权重，再选执黑或执白。点击交叉点落子，点击 **停一手** 让过一回合。棋谱用 GTP 坐标。使用 `--checkpoint unizero=/path/to/checkpoint.pth.tar` 或 `--checkpoint muzero=/path/to/checkpoint.pth.tar` 添加所选棋盘大小的模型。

## Bot-mode 训练与评估

两种棋盘均支持 MuZero 和 UniZero，训练默认对初级 Bot。训练、评估和加载权重时使用同一个 `--board-size`。可加 `--smoke-test` 在 CPU 上检查采样、学习更新和保存。

```bash
python -m zoo.board_games.go.entry.train_bot muzero --board-size 9
python -m zoo.board_games.go.entry.train_bot unizero --board-size 19 --max-env-step 500000
python -m zoo.board_games.go.entry.evaluate_bot unizero /path/to/checkpoint.pth.tar \
    --board-size 19 --bot-difficulty easy --side black --episodes 24 \
    --seeds 63100 63101 63102 63103 --simulations 50 --device cuda
```

用 `--side black` 评估先手，用 `--side both` 交替评估两个颜色。共享预训练入口用 `--game go9` 或 `--game go19` 选择大小。 [回放、续训和教师棋谱说明](../README_zh.md)

## 初步结果

以下从零训练的最终 checkpoint 约训练 500k 个智能体决策。各组执黑对初级 Bot，用 4 个留出种子各评估 24 局，每步搜索 50 次。9×9 UniZero 的叶子批大小为 4。

| 棋盘 | 算法 | 胜／和／负 |
| --- | --- | ---: |
| 9×9 | MuZero | 0／0／96 |
| 9×9 | UniZero | 2／0／94 |
| 19×19 | MuZero | 0／0／96 |

另一个 9×9 MuZero 实验用教师棋谱热启动，在线预算约 2M 个决策。执黑对初级 Bot、每步搜索 10 次的同一组 24 局留出评估中，按训练内成绩选出的 checkpoint 为 **24 胜、0 和、0 负**，最终 checkpoint 为 **16 胜、0 和、8 负**。
