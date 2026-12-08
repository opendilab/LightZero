# LightZero 棋类对手

[English](README.md)

可以使用可设种子的 CPU Bot 对弈、训练或评估 checkpoint。三个环境共用四档难度，分别为 `random`（随机）、`easy`（初级）、`medium`（中级）和 `hard`（高级）。

```bash
pip install -e '.[board_games]'
```

| 棋类 | 指南 | Bot-mode 预设 | 网页端口 |
| --- | --- | --- | ---: |
| 中国象棋 | [中文](chinese_chess/README_zh.md) · [English](chinese_chess/README.md) | AlphaZero、MuZero、UniZero | 8765 |
| 国际象棋 | [中文](chess/README_zh.md) · [English](chess/README.md) | MuZero、UniZero | 8766 |
| 9×9 和 19×19 围棋 | [中文](go/README_zh.md) · [English](go/README.md) | MuZero、UniZero | 8767 和 8768 |

## 对固定 Bot 训练

Bot-mode 下智能体先走。一次环境步执行智能体着法，棋局继续时再执行 Bot 应答。返回的观测对应下一次智能体决策，`to_play=-1`。对局中间奖励为 0，胜、和、负的终局奖励分别为 +1、0、−1。训练全程使用 `--bot-difficulty` 指定的对手，预设默认为 `easy`。

```bash
python -m zoo.board_games.chinese_chess.entry.train_bot muzero --seed 0
python -m zoo.board_games.chinese_chess.entry.train_bot unizero --seed 0 \
    --unizero-history --retain-context-activations --mcts-leaf-batch-size 4 \
    --num-simulations 25 --eval-simulations 50
```

- `--smoke-test` 在 CPU 上快速检查采样、学习更新和权重保存。
- MuZero 和 UniZero 可以用 `--replay-ratio` 按采集决策数分配更新次数。启用 `--prioritized-replay` 后，回放按价值预测误差采样，并使用重要性权重。
- `--unizero-history` 启用基于历史的学习与回放。两个提速选项分别保留上下文预测头的激活、合批推理同一棵树的多个叶子。并发搜索可能改变访问次数，复现成绩时让评估使用相同的叶子批大小。 [UniZero 历史与提速选项](../../docs/source/tutorials/algos/unizero_mspacman_10m_zh.md)
- `--init-weights` 加载模型权重并创建新的优化器。中国象棋 MuZero 和各棋类 UniZero 支持用 `--checkpoint` 恢复已保存的迭代数与环境步数。可用 `--resume-buffer-min-transitions` 设置续训前重新填充的回放量。

## 评估 checkpoint

将模型配置 JSON 放在 checkpoint 同目录或上一级目录。评估和网页入口读取它来构建模型。

```bash
python -m zoo.board_games.go.entry.evaluate_bot unizero /path/to/checkpoint.pth.tar \
    --board-size 9 --bot-difficulty easy --side black --episodes 24 \
    --seeds 63100 63101 63102 63103 --simulations 50 --device cuda
```

该命令每个种子评估 24 局，输出胜、和、负和平均回报。评估与训练相同的先手时，中国象棋选红方，国际象棋选白方，围棋选黑方。`--side both` 交替评估两个颜色，并报告分颜色成绩。比较时固定对手、对局上限和搜索预算，用独立于训练及权重筛选的留出种子评估多个在线 checkpoint。

## 可选的教师棋谱热启动

共享预训练入口接受 `--game chinese_chess`、`--game chess`、`--game go9` 或 `--game go19`。生成棋谱时教师交替执两个颜色。

```bash
python -m zoo.board_games.entry.pretrain_from_bot --game go9 generate data/go9/teacher.jsonl \
    --teacher hard --opponent easy --games 800 --seed 11000
python -m zoo.board_games.entry.pretrain_from_bot --game go9 train \
    data/go9/teacher.jsonl data/go9/warmup_unizero/checkpoint.pth.tar \
    --algorithm unizero --device cuda
python -m zoo.board_games.go.entry.train_bot unizero --board-size 9 --bot-difficulty easy \
    --init-weights data/go9/warmup_unizero/checkpoint.pth.tar
```

JSONL 每行是一局从标准开局开始的完整棋谱。`actions` 按实际走棋顺序记录 LightZero 动作 ID，`teacher_color` 为教师执棋颜色（先手 1、后手 −1），`outcome` 为教师视角的结果（1、0 或 −1）。可选的 `teacher_actions` 为每个教师回合提供策略标签，世界模型仍以实际着法为输入。读取时会按游戏规则校验着法和终局结果。报告热启动成绩时注明初始化方式。
