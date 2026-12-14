# 棋类游戏

[English](README.md)

安装 LightZero 后，在仓库根目录运行示例。

```bash
python -m pip install -e .
```

| 棋种 | 命令行参数 | 固定 Bot 训练算法 | 网页端口 |
| --- | --- | --- | ---: |
| [中国象棋](chinese_chess/README_zh.md) | `chinese_chess` | AlphaZero、MuZero、UniZero | 8765 |
| [国际象棋](chess/README_zh.md) | `chess` | MuZero、UniZero | 8766 |
| [9×9 围棋](go/README_zh.md) | `go9` | MuZero、UniZero | 8767 |
| [19×19 围棋](go/README_zh.md) | `go19` | MuZero、UniZero | 8768 |

## 对战、训练与评估

```bash
python -m zoo.board_games.entry.play_web go9
python -m zoo.board_games.entry.train_bot go9 unizero --smoke-test --exp-name runs/go9-smoke
python -m zoo.board_games.entry.evaluate_bot go9 unizero runs/go9-smoke/ckpt/iteration_1.pth.tar \
    --side black --episodes 2 --seeds 63100 --simulations 2 --max-plies 12
```

打开 `play_web` 打印的本地网址，选择执棋方和 `random`、`easy`、`medium` 或 `hard` 难度。传入 `--checkpoint unizero=runs/go9-smoke/ckpt/iteration_1.pth.tar` 或相应的 MuZero 权重即可添加模型对手。

训练默认对战固定的 `easy` Bot。每个环境步执行智能体着法，若对局继续则执行 Bot 的应手。下一帧是智能体的决策状态，`to_play=-1`。中间奖励为 0，终局胜、和、负分别为 +1、0、−1。CPU 试跑会执行采集、更新和保存权重。

长训可使用 `train_bot go9 unizero --seed 0 --max-env-step 500000`。

评估使用对应棋种的权重，并将 `board_game_model.json` 或 `xiangqi_model.json` 保留在 `ckpt/` 的同级目录。结果包含胜、和、负和平均回报。用 `--side both` 交替执棋。对比时固定对手、执棋方、着法上限和搜索预算，评估种子独立于训练和权重筛选。

- `--unizero-history` 启用历史条件学习与回放。`--retain-context-activations` 和 `--mcts-leaf-batch-size` 调整计算与显存开销。复评时沿用相同的叶子批大小。[UniZero 配置说明](../../docs/source/tutorials/algos/unizero_mspacman_10m_zh.md)
- `--init-weights` 加载权重并创建新优化器。中国象棋 MuZero 和 UniZero 支持用 `--checkpoint` 恢复训练计数，并用 `--resume-buffer-min-transitions` 补充回放。

## 留出评估结果

以下末尾权重以种子 0 从零训练约 500k 个智能体决策。评估固定 `easy` Bot 和训练执棋方，每步 50 次模拟，种子 63100–63103 各 24 局。UniZero 的叶子批大小为 4。

| 棋种 | MuZero 胜／和／负 | UniZero 胜／和／负 |
| --- | ---: | ---: |
| 中国象棋 | 0 / 0 / 96 | 0 / 0 / 96 |
| 国际象棋 | 0 / 11 / 85 | 0 / 16 / 80 |
| 9×9 围棋 | 0 / 0 / 96 | 2 / 0 / 94 |
| 19×19 围棋 | 0 / 0 / 96 | — |

## 用 Bot 棋谱初始化

```bash
python -m zoo.board_games.entry.pretrain_from_bot --game go9 generate data/go9/teacher.jsonl
python -m zoo.board_games.entry.pretrain_from_bot --game go9 train \
    data/go9/teacher.jsonl runs/go9-warmup/model.pth.tar --algorithm unizero
```

训练时用 `train_bot --init-weights` 加载所得权重。每行 JSONL 包含一局完整棋谱的 LightZero 动作 ID `actions`、教师执棋方 `teacher_color`（先手为 1，后手为 −1）及教师视角的结果 `outcome`。可选字段 `teacher_actions` 提供教师回合的策略目标。加载器按棋规验证着法和终局结果。
