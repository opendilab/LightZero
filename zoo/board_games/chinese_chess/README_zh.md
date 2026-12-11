# 中国象棋（Xiangqi）

[English](README.md) · [棋类总览](../README_zh.md)

## 背景

这个环境用来训练和评估从标准开局对弈的策略。固定难度和种子的 Bot 便于复测 checkpoint。内置规则也支持逐着法自博弈，供 AlphaZero 搜索和网页对弈使用。

## 开源实现参考

Bot 的迭代加深、搜索预算和着法排序参考了 Pikafish、Fairy-Stockfish 和象棋巫师轻量版。LightZero 用本地 Python 规则判定合法着法和终局，内置 Bot 在 CPU 上运行。 [Pikafish](https://github.com/official-pikafish/Pikafish) · [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish) · [象棋巫师轻量版](https://github.com/xqbase/xqwlight)

## LightZero 适配

| 部件 | 约定 |
| --- | --- |
| 棋盘和规则 | 10×9 棋盘。规则处理蹩马腿、塞象眼、炮架、九宫、过河限制和将帅照面，并过滤使己方被将军的着法。 |
| 观测 | 默认形状为 `(57, 10, 9)`，包含最近 4 帧的双方棋子平面和 1 个行棋方平面。黑方视角旋转 180°，着法同步转换。`channel_last=True` 时形状为 `(10, 9, 57)`。 |
| 动作 | `Discrete(2086)`。用 `action_mask` 获取当前合法动作。动作 ID、物理着法和 ICCS 坐标可以互转。 |
| 终局 | 将死、困毙或被吃将／帅的一方判负。三次重复、60 回合无吃子或达到步数上限时判和。正式赛事对长将、长捉有额外裁定。 |

`play_with_bot_mode` 下智能体执红先走。一次环境步执行智能体着法，棋局继续时再执行 Bot 应答。观测的 `to_play=-1`，UniZero 预设的时间索引按智能体决策递增。中间奖励为 0，终局按智能体视角返回 +1、0 或 −1。默认每局限制 500 个物理着法，最多 250 次智能体决策。随机应答使同一局面的同一着法可能产生不同的下一观测。

`self_play_mode` 下每步执行一个物理着法，`to_play` 标识当前玩家。可用 `simulate_action` 获取下一局面副本。终端人类对手通过 `eval_mode` 和 `agent_vs_human=True` 接入。

```python
from zoo.board_games.chinese_chess.envs.chinese_chess_env import ChineseChessEnv

env = ChineseChessEnv(dict(battle_mode='play_with_bot_mode', bot_difficulty='easy'))
env.seed(0)
obs = env.reset()
transition = env.step(env.legal_actions[0])
```

规则、动作编码和环境接口分别位于 `envs/xiangqi.py`、`envs/action_encoding.py` 和 `envs/chinese_chess_env.py`。

## Bot 难度

| 难度 | 走棋策略 |
| --- | --- |
| `random` | 在合法着法中均匀抽样 |
| `easy` | 65% 的回合随机走棋，其余回合做一步子力和位置评估，最多搜索 128 个节点 |
| `medium` | 迭代加深 Alpha–Beta 搜索，最多两步、600 个节点 |
| `hard` | 迭代加深 Alpha–Beta 搜索，最多三步、2,400 个节点 |

达到节点上限时，Bot 使用最近一次完整搜索选出的着法。随机走棋和同分选择由对局种子控制。训练用 `--bot-difficulty` 选档，直接调用环境时使用 `bot_difficulty`。

## 人机对弈

在仓库根目录安装依赖并启动网页端。

```bash
pip install -e '.[board_games]'
python -m zoo.board_games.chinese_chess.entry.play_web
```

打开 `http://127.0.0.1:8765`，选择 Bot 难度并选执红或执黑。启动时可用 `--checkpoint muzero=/path/to/checkpoint.pth.tar` 或 `--checkpoint unizero=/path/to/checkpoint.pth.tar` 添加训练权重。每个参数添加一个菜单项，GPU 推理使用 `--device cuda`。

也可在终端执红对随机 Bot。输入 ICCS 坐标，例如 `h9g7`，输入 `q` 退出。

```bash
python -m zoo.board_games.chinese_chess.entry.chinese_chess_random_bot_human --seed 0
```

终端对战模型时人类执黑。以下两个入口默认每步搜索 200 次。自定义模型规模可用 `--num-res-blocks` 和 `--num-channels` 指定。

```bash
python -m zoo.board_games.chinese_chess.entry.chinese_chess_alphazero_bot_human /path/to/az.pth.tar
python -m zoo.board_games.chinese_chess.entry.chinese_chess_muzero_bot_human /path/to/mz.pth.tar
```

## Bot-mode 训练与评估

三种算法均默认对初级 Bot 训练。AlphaZero 用规则环境搜索，MuZero 和 UniZero 用学习到的模型搜索。指定 `--bot-difficulty random` 可以训练随机对手基线。

首次运行 AlphaZero 时，在仓库根目录为当前 Python 编译 CTree。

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

| 设置 | AlphaZero | MuZero | UniZero |
| --- | ---: | ---: | ---: |
| 采样／评估环境数 | 8／4 | 8／4 | 8／4 |
| 每步默认搜索次数 | 50 | 50 | 25 |

用 `--smoke-test` 在 CPU 上快速检查采样、学习更新和保存。用 `--max-env-step`、`--seed` 和 `--eval-seed` 设置训练预算及种子。`--num-simulations` 设置采集搜索次数，UniZero 可用 `--eval-simulations` 单独设置评估搜索次数。`--exp-name` 设置运行目录。保留 `ckpt/` 同级的 `xiangqi_model.json`，供网页和独立评估恢复模型结构。 [回放、续训和教师棋谱说明](../README_zh.md)

以下评估每个留出种子对弈 24 局，输出胜、和、负和平均回报。正式比较时固定执棋方、对手、对局上限和搜索预算。`--side red` 与训练的先手设置一致，`--side both` 则交替执两个颜色。评估 UniZero 时将算法参数改为 `unizero`，并指定对应的叶子批大小。已有的 `evaluate_random_bot` 入口支持 AlphaZero 随机对手基线。

```bash
python -m zoo.board_games.chinese_chess.entry.evaluate_bot muzero /path/to/checkpoint.pth.tar \
    --bot-difficulty easy --side red --episodes 24 --simulations 50 \
    --seeds 63100 63101 63102 63103 --device cuda
```

## 初步结果

### 从零训练

训练种子为 0，优化版和课程组启用优先回放。课程组先对随机 Bot 训练约 100k 步，再用各自的在线 checkpoint 对初级 Bot 续训至累计 500k。评估均执红对初级 Bot，上限 500 个物理着法，每步搜索 50 次。UniZero 的叶子批大小为 4。每份权重用留出种子 63100–63103 各评估 24 局，训练步数按智能体决策计。

| 算法 | 配置 | 训练步数 | 胜／和／负 |
| --- | --- | ---: | ---: |
| MuZero | 对照 `4fe496a2` | 500,008 | 0／0／96 |
| MuZero | 优化版 `e3f9e176` | 253,470 | 0／1／95 |
| MuZero | 优化版 `e3f9e176` | 500,024 | 0／0／96 |
| MuZero | 随机 Bot 课程 `4c82c43f` | 500,227 | 0／2／94 |
| UniZero | 对照 `4fe496a2` | 500,017 | 0／0／96 |
| UniZero | 优化版 `e3f9e176` | 256,585 | 0／2／94 |
| UniZero | 优化版 `e3f9e176` | 500,191 | 0／0／96 |
| UniZero | 随机 Bot 课程 `4c82c43f` | 500,041 | 0／1／95 |

### 教师棋谱热启动

UniZero 用教师棋谱初始化后在线训练约 300k 个智能体决策。执红对初级 Bot，每步搜索 12 次，用留出种子 7102 和 7103 各评估 12 局，成绩为 **14 胜、0 和、10 负**。
