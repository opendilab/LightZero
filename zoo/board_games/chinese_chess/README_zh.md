# 中国象棋

[English](README.md) · [安装、训练与评估](../README_zh.md)

通用命令的棋种参数为 `chinese_chess`。网页支持执红或执黑，棋谱采用 ICCS 记法。

```bash
python -m zoo.board_games.entry.play_web chinese_chess
python -m zoo.board_games.entry.train_bot chinese_chess muzero --smoke-test
```

环境提供 `(57, 10, 9)` 观测和长度为 2,086 的合法动作掩码。黑方的观测和动作会旋转到当前行棋方视角。固定 Bot 训练时智能体执红，每局最多 500 个单方着法，即最多 250 个智能体决策。用 `--side red` 复评。`battle_mode='self_play_mode'` 下每步执行一个单方着法。

| Bot | 着法选择 |
| --- | --- |
| `random` | 均匀随机选合法着法 |
| `easy` | 65% 的回合随机走棋，其余回合搜索 1 层，最多 128 个节点 |
| `medium` | 搜索至 2 层，最多 600 个节点 |
| `hard` | 搜索至 3 层，最多 2,400 个节点 |

## AlphaZero 与终端对战

运行 `alphazero` 配置前，使用 CMake 和当前 Python 解释器构建 AlphaZero 的 C++ 树。

```bash
python -m pip install pybind11
az_ctree=lzero/mcts/ctree/ctree_alphazero
cmake -S "$az_ctree" -B "$az_ctree/build" \
    -DPython3_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build "$az_ctree/build" --parallel
python -m zoo.board_games.entry.train_bot chinese_chess alphazero --smoke-test
```

[终端入口](entry/)支持随机、AlphaZero 和 MuZero 对手，可输入 `h9g7` 等 ICCS 着法或用 `q` 退出。

## 课程训练结果

两组使用种子 0 和优先回放，先对随机 Bot 训练约 100k 个决策，再切换到初级 Bot，累计训练 500k。按[通用留出评估口径](../README_zh.md#留出评估结果)，MuZero 为 0 胜、2 和、94 负，UniZero 为 0 胜、1 和、95 负。
