# 中国象棋（Xiangqi）

[English](README.md)

LightZero 内置中国象棋规则、动作编码和可调难度的 Bot，并提供 AlphaZero、MuZero、UniZero 训练、checkpoint 评估和网页对弈入口。

## 快速开始

在 LightZero 项目根目录执行以下命令。MuZero 和 UniZero 预设使用 CTree 搜索，对初级 Bot 训练。AlphaZero 预设使用随机 Bot。

```bash
# AlphaZero
python -m zoo.board_games.chinese_chess.config.chinese_chess_alphazero_bot_mode_config

# MuZero
python -m zoo.board_games.chinese_chess.config.chinese_chess_muzero_bot_mode_config

# UniZero
python -m zoo.board_games.chinese_chess.config.chinese_chess_unizero_bot_mode_config
```

统一入口支持设置对手难度、种子和训练预算。

```bash
python -m zoo.board_games.chinese_chess.entry.train_bot muzero \
    --bot-difficulty easy --max-env-step 2000000 --eval-episodes 24
python -m zoo.board_games.chinese_chess.entry.train_bot unizero \
    --bot-difficulty easy --max-env-step 500000 --eval-interval-envsteps 20000 --eval-episodes 24
```

使用 `--smoke-test` 在 CPU 上验证采样、学习更新与保存。用 `--eval-seed` 配置独立的评估种子。UniZero 可以通过 `--checkpoint` 恢复 learner checkpoint 中的模型和步数，续训时保留原模型结构参数。

```bash
python -m zoo.board_games.chinese_chess.entry.train_bot --help
```

### Bot 难度

通过环境选项 `bot_difficulty` 或训练参数 `--bot-difficulty` 选择档位。

| 难度 | 走棋方式 |
| --- | --- |
| `random`（随机） | 在合法着法中均匀抽样 |
| `easy`（初级） | 65% 的回合随机走棋，其余回合用一步搜索比较子力和位置 |
| `medium`（中级） | 迭代加深 Alpha–Beta 搜索，上限两步、600 个节点 |
| `hard`（高级） | 迭代加深 Alpha–Beta 搜索，上限三步、2,400 个节点 |

达到节点上限时使用上一轮完成搜索得到的最佳着法。种子控制随机走棋和同分着法的选择。搜索预算和走法排序参考了 [Pikafish](https://github.com/official-pikafish/Pikafish)、[Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish) 和 [象棋巫师轻量版](https://github.com/xqbase/xqwlight)。

### 用 Bot 对局预训练 MuZero 或 UniZero

从标准开局生成完整棋局，学习教师着法和对局结果。在线训练用 `--init-weights` 加载模型并重新初始化优化器。给预训练的 `train` 子命令加 `--algorithm unizero` 可训练 UniZero。 [教师数据和评估说明](../README.md)

```bash
python -m zoo.board_games.chinese_chess.entry.pretrain_from_bot generate data/chinese_chess/teacher.jsonl \
    --teacher medium --opponent easy --games 1200
python -m zoo.board_games.chinese_chess.entry.pretrain_from_bot train data/chinese_chess/teacher.jsonl \
    data/chinese_chess/warmup/muzero.pth.tar --device cuda
python -m zoo.board_games.chinese_chess.entry.train_bot muzero \
    --init-weights data/chinese_chess/warmup/muzero.pth.tar --bot-difficulty easy
```

## MDP 定义

环境注册名为 `chinese_chess`，动作空间和观测空间符合 DI-engine 环境接口。

| 部件 | 定义与实现 |
| --- | --- |
| 状态 `s` | `XiangqiState` 保存 10×9 棋盘、轮到谁、半回合无吃子计数、总 ply、重复局面信息和稳定位置哈希。环境另外保存最近 4 帧棋盘历史。 |
| 观测 `obs['observation']` | 默认形状 `(57, 10, 9)`、`float32`。4 帧 × 14 个二值棋子平面（当前方 7 类棋子、对手 7 类棋子）再加 1 个 side-to-move 平面。黑方行棋时棋盘旋转 180°，因此网络始终从当前行棋方视角看“向前”。`channel_last=True` 时形状为 `(10, 9, 57)`。 |
| 合法动作掩码 | `obs['action_mask']` 是长度 2,086 的 `int8` 向量；1 表示当前局面合法，0 表示非法。策略和搜索应使用该掩码，不应直接在全部动作中采样。 |
| 动作 `a` | `Discrete(2086)`。2,086 个标签覆盖几何上可能的车/炮/帅/兵直线着法、马着法，以及受九宫和河界约束的士/象着法；具体合法性由规则引擎判定。标签与 `action_encoding.py` 中的 `action_to_move`、`move_to_action` 双向转换。 |
| 奖励 `r` | 非终局为 0；终局从 agent 视角返回胜利 `+1`、失败 `-1`；将死、困毙或吃掉将/帅按输棋处理；三次重复、60 回合无吃子或达到步数上限为和棋 0。 |
| 终止 `done` | 由规则结果或 `max_episode_steps` 触发。默认上限为 500 个物理 ply；`info['eval_episode_return']` 在终局提供整局结果。 |
| `to_play` | `self_play_mode` 中为当前玩家索引；`play_with_bot_mode` 中固定为 `-1`，表示 agent 视角的单玩家 bot 对局。`current_player_index` 仍记录规则引擎当前轮到红方还是黑方。 |

### 两种主要 battle mode

- `self_play_mode`：一次 `env.step(action)` 只执行一个物理着法，执行后轮换行棋方。这是 AlphaZero 自博弈和模拟环境使用的模式。
- `play_with_bot_mode` 中 agent 先走，若棋局继续则由 Bot 应答。一次环境 step 返回应答后的局面与 agent 视角的奖励。默认每局最多 500 个物理 ply，约 250 次 agent 决策。用 `env.seed(seed)` 复现 Bot 的走棋序列。UniZero 预设使用 `timestep_unit='decision'`，让时间索引按 agent 决策递增。
- `eval_mode`：默认仍使用 bot；当 `agent_vs_human=True` 时，第二个半步由终端人类输入。

`play_with_bot_mode` 把对手回合封装进 agent transition，便于训练“对随机 bot 作战”的单玩家策略；但对 MuZero 而言，bot 着法是 agent action 之后发生的未观测随机转移，动力学网络只能学习其近似分布。若要检查逐 ply 的确定性规则转移，应使用 `self_play_mode` 或直接调用 `simulate_action`。

## 实现结构

- `envs/xiangqi.py`：独立规则核心。实现棋子走法、蹩马腿、塞象眼、炮架、九宫和过河限制、将帅照面、自将过滤、将死/困毙、重复局面及 60 回合无吃子判和。
- `envs/action_encoding.py`：生成固定的 2,086 个动作标签，提供动作/棋盘起终点/ICCS 字符串之间的转换，以及黑方视角所需的 180° 镜像动作映射。
- `envs/chinese_chess_env.py`：维护观测历史、视角规范化、动作掩码、bot/human 回合、奖励和终止逻辑。`board` 字段将棋盘、历史、回合计数和位置哈希压缩为 `int16`，供 CTree reset/clone 使用。
- `envs/bot.py` 实现可设种子与搜索预算的内置对手。
- `config/*_bot_mode_config.py` 提供 AlphaZero、MuZero 和 UniZero 预设。
- `entry/train_bot.py` 用于训练，`entry/evaluate_bot.py` 用于 MuZero、UniZero 的批量 checkpoint 评估，`entry/play_web.py` 用于网页对弈。
- `entry/chinese_chess_random_bot_human.py`：最小终端示例，人类执红、内置随机 bot 执黑。

## 当前默认训练设置

预设使用 8 个采样环境、4 个评估环境、学习率 `3e-4` 的 AdamW，每局上限 500 个物理 ply。MuZero 使用表示、动力学和预测网络，默认搜索 50 次。UniZero 使用适配 10×9 棋盘的编码器和 Transformer 世界模型，默认搜索 25 次。两个算法的奖励和值分布范围均为 `(-1, 2, 1)`，覆盖终局回报 `{-1, 0, +1}`。

通过 `--exp-name` 指定训练目录。训练入口将模型结构写入与 `ckpt/` 同级的 `xiangqi_model.json`，供网页与评估入口恢复模型结构。评估时可以选用最佳模型或定期保存的 checkpoint。

## 收敛评估

训练过程中的 evaluator 使用平均回报：

```text
mean_return = win_rate - loss_rate
```

默认平均回报达到 `0.9` 会提前停止。用训练外的固定种子评估胜、和、负与平均回报。`--side both` 从标准开局交替执红和执黑。

```bash
python -m zoo.board_games.chinese_chess.entry.evaluate_bot muzero /path/to/checkpoint.pth.tar \
    --bot-difficulty easy --episodes 100 --seeds 21000 21001 21002 --side both --simulations 25
```

将算法参数改为 `unizero` 即可评估 UniZero。使用 `--bot-difficulty random` 评估随机基线。原有 `evaluate_random_bot` 入口仍支持 AlphaZero 和 MuZero。

## 网页对弈

```bash
python -m zoo.board_games.chinese_chess.entry.play_web \
    --checkpoint muzero=/path/to/muzero/ckpt/checkpoint.pth.tar \
    --checkpoint unizero=/path/to/unizero/ckpt/checkpoint.pth.tar
```

打开 `http://127.0.0.1:8765`，选择难度或 checkpoint，再选执红或执黑。每个 `--checkpoint` 添加一个菜单选项，直接启动即可对战内置 Bot。需要 GPU 推理时加 `--device cuda`。

## 终端人机对战

两个入口都加载 checkpoint 作为红方 bot，人类执黑。默认每个 bot 决策使用 200 次搜索：

```bash
python -m zoo.board_games.chinese_chess.entry.chinese_chess_alphazero_bot_human \
    /path/to/ckpt_best.pth.tar --simulations 200

python -m zoo.board_games.chinese_chess.entry.chinese_chess_muzero_bot_human \
    /path/to/ckpt_best.pth.tar --simulations 200
```

终端显示棋盘并等待人类输入 ICCS 坐标。列为 `a`–`i`，行为 `0`–`9`，例如 `h9g7` 表示从 h9 走到 g7。输入 `q`、`quit` 或 `exit` 退出。棋盘字符为：`K/k` 将、`A/a` 士、`E/e` 象、`H/h` 马、`R/r` 车、`C/c` 炮、`P/p` 兵/卒。若训练使用了非默认模型规模，请同步传入 `--num-res-blocks` 和 `--num-channels`。

## 终端人类 vs 内置随机 bot

如果只想了解环境接口而不加载 checkpoint，可以运行：

```bash
python -m zoo.board_games.chinese_chess.entry.chinese_chess_random_bot_human --seed 0
```

人类执红，在终端输入 ICCS 走法；每次人类走子后，`play_with_bot_mode`
会自动让黑方执行一个均匀随机的合法动作。这是随机基线示例，不是 Xiangqi MCTS 引擎。

## 直接使用环境

```python
from zoo.board_games.chinese_chess.envs.chinese_chess_env import ChineseChessEnv

env = ChineseChessEnv({'battle_mode': 'play_with_bot_mode'})
obs = env.reset()
action = env.legal_actions[0]
timestep = env.step(action)
print(obs['observation'].shape, obs['action_mask'].sum())
```

需要逐个物理着法时：

```python
env = ChineseChessEnv({'battle_mode': 'self_play_mode'})
env.reset()
next_env = env.simulate_action(env.legal_actions[0])  # 不修改 env 本身
```

## 规则边界

当前实现将三次重复统一判为和棋；复杂赛事中的长将、长捉等裁定不在范围内。该取舍让训练环境的终止和奖励定义稳定、可复现，但不等同于所有正式比赛裁判规则。
