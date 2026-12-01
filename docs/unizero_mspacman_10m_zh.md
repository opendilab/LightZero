# UniZero MsPacman 10M 长训交接

更新于 2026-12-01。开发分支为 `experiment/unizero-mspacman-1130`。目标是在 `ALE/MsPacman-v5` 的 **10M 环境决策步**内，看到完整游戏原分在后半程继续提升。每个决策重复 4 帧。已有实验复现了多处采集、回放与搜索历史错误。各项修复对 10M 得分的贡献仍待长训验证。

## 从哪组结果出发

| 参照 | 已观察到什么 | 比较时要保留的差异 |
|---|---|---|
| 历史 MuZero MsPacman | 5.70M 步三局均分 3,087，同期 UniZero 旧基线在 5.90M 步六局均分 1,540 | MuZero 叠四帧灰度，递归预测的状态直接接受策略和价值监督。它用 SGD、unroll 5、1M 回放、replay ratio 0.25、重分析频率 0.02。本轮 UniZero 用单帧 RGB、Transformer 历史、AdamW、unroll 10、500k 回放、ratio 0.1 |
| 历史 UniZero Pong | 两个训练种子分别在 100,397 / 120,501 步达到三局均分 19 | Pong 奖励只有 −1、0、+1。MsPacman 的豆子、能量豆和吃鬼分值不同，sign 裁剪会合并它们。相同动作下切换按命终止，Pong 的 2,500 步轨迹相同，MsPacman 到第 195 步已分歧 |
| H200 历史 A–H | 0.9–1.8M 的十次同预算评估中，按命训练的 A/B 均分 869/1,771，整局训练的 C/D 为 1,148/1,136。B/D 给决策头补足真实历史 | E–H 修复回放边界，再交叉比较 sign 与原分/10、TD5 与 TD15。F 使用每命、原分/10、TD5，是 H100 对照的起点 |

## 哪些问题已经定位

1. **续命和清缓存会丢失决策历史。** 旧 collector 在 14 次开局或续命首决策中有 4 次读到上一条命的末帧，并写入回放。修复后 14/14 次首决策对齐。学习更新后用真实观测和动作重建各环境的历史；旧独立评估还有 CUDA 布局差异，会让同一帧的编码无法精确命中缓存。统一为连续 NCHW 后，固定 B 权重的小探针命中从 0/114 到 114/114。同一 1,886,702 步权重、同六个种子重评，均分从 378.3 修正为 2,151.7。这是评估修正，两次用的是同一策略权重。[缓存输入](https://github.com/opendilab/LightZero/blob/fc225baa/lzero/model/unizero_world_models/world_model.py#L1544)
2. **存储切段、时间截断和真正终止需要不同 TD 目标。** 旧回放会丢弃有真实后继的片尾位置，有时还把抽中的末动作映射到更早的位置。现在按位置检查奖励与 bootstrap 帧。游戏结束或按命训练的丢命可结清尾部回报。人工切段或时间截断仍需可见的 bootstrap 状态。实采 191 段、16,686 个自有转移，可抽位置由 15,388 增至 16,682。[边界回归测试](https://github.com/opendilab/LightZero/blob/fc225baa/lzero/mcts/tests/test_unizero_replay_boundaries.py)
3. **决策头历史与转移头历史是两个开关。** 本轮四组都对齐决策头和 bootstrap 的历史。`history` 另外让奖励、下一潜变量预测读取搜索时的动作历史窗口，并用 `transition_mask` 监督有真实后继的动作。例如末动作 `a1` 确实产生了奖励和末帧 `o2`，就用奖励和目标编码器的 `encode(o2)` 训练这次转移。填充帧和未执行动作没有标签。旧 B/F 权重上，固定价值头历史、只切换转移头历史，96 个局面的一步 Q 最优动作分别改变 22/10 个。它证明历史会改变排序。哪组对各动作估计更准，仍需同预算权重和同一批 ALE 分支实测。[回放掩码](https://github.com/opendilab/LightZero/blob/fc225baa/lzero/mcts/buffer/game_buffer_unizero.py#L428) · [动作窗口](https://github.com/opendilab/LightZero/blob/fc225baa/lzero/model/unizero_world_models/reanalysis_context.py#L300) · [损失实现](https://github.com/opendilab/LightZero/blob/fc225baa/lzero/model/unizero_world_models/world_model.py#L2911)
4. **TD30 有实测依据，长期收益待验。** 在修正缓存后的 B 六局轨迹上，用在线 V 构造 TD5/15/30，与实际到丢命的折扣回报比较（B 的奖励经 sign 裁剪），首命绝对误差均值为 23.27/21.75/19.53，后续生命为 2.90/2.47/1.86。正式训练用 target V。另有 18 个丢命样本，当步换动作都来不及，其中 15 个可在早 18–32 个决策时改一个动作来推迟丢命。当前搜索仍按 `r + γV` 回传。显式预测终止并阻断后继价值是待测假设。DreamerV3 的原始奖励和 continuation 实现可作独立对照。[DreamerV3 实现](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3) · [DI-engine 教学说明](https://github.com/puyuan1996/DI-engine/blob/eafe1449f27cc37359d5e547fb1059aea8e174fb/ding/bonus/dreamer/README.md)

## H100-2 实验怎么读

| 训练任务（seed 0） | 变量与预算 | 整局原分评估 |
|---|---|---|
| UniZero MsPacman，`fc225baa` | TD5 的 `control` / `history`，TD30 的 `td30` / `history_td30`。四组均按命训练、奖励原分/10、采集/评估搜索 25/50 次，各 10M 步 | 每 100k 步 6 局，记录首命和后续生命原分。满预算用最终断点在 30 个预留种子上复核 |
| MuZero MsPacman，`77cb3a7d` | `muzero_mspacman` 从头复跑历史基线，10M 步 | 每 100k 步 3 局 |
| UniZero Pong，`77cb3a7d` | `pong_control` / `pong_history` 的学习配置只差 `learner_transition_context`。两组均为 TD5，训练奖励也乘 0.1 | 每 20k 步 6 局，原分均值 ≥19 或达到 400k 步结束 |

判断持续提升时，按环境步对齐，分别比较 (4M,6M]、(6M,8M]、(8M,10M] 的窗口均分，并保留逐局分数和训练 seed。先在相同 TD 下比较 history 的增益，再在相同历史设置下比较 TD30。另台 H100 的 seed 1 计入比较前应核对其实际进度。若要判断动作排序，可从相同 ALE 快照分别执行 9 个首动作，用共同的后续策略估计回报，比较同预算 control/history 权重。运行配方以源码和每次训练的 `total_config.py` 为准。[实验配方](https://github.com/opendilab/LightZero/blob/77cb3a7d/zoo/atari/entry/mspacman/sweep.py)

## 12 月 1 日的取舍

本机整局训练 C 在 1.0–1.9M、2.0–2.9M、3.0–3.9M、4.0–4.7M 的窗口均分分别为 1,155、1,130、1,140、1,106。D 在前两窗为 1,162、1,190。两组已停，恢复权重位于各自运行目录的 `screening_checkpoint.pth.tar`。H100-2 的 TD5 history 在 0.1–0.5M 的五次六局均分依次为 955、1,385、1,423、1,598、2,038。新的 10M 组沿用这套设置，每 100k 步评估六局原分。

| 组名 | 可检验的改动 |
|---|---|
| `mspacman_history_local` | 奖励和价值标签把平滑质量分给相邻档位，保留标量期望。旧全局均匀平滑下，目标 40 即使拟合完美也解码成 33.40；新方式解码成 40.00。和同期 TD5 history 比较后半程得分 |
| `qbert_history` | 将 TD5 history 配方迁移至 `ALE/Qbert-v5`（6 个动作），保留已跑过的均匀平滑、原分/10 与每命训练。Qbert 长训效果待验证 |

两个新组共用一处回放修正。在非终止截断处，如果最后一帧和前面的奖励都已存储，可用该帧的网络价值 bootstrap。五步、TD2 的样例原来只准入三个起点，修正后准入四个。该位置手算目标为 `4 + 0.5×5 + 0.25×15 = 10.25`。真正终止仍结清回报。老组使用冻结代码，因此新旧 MsPacman 之间同时存在边界修正和平滑方式两个差异。

## 换机器后从哪里接手

**H100-2 查看各组实时结果**。在该机执行以下只读命令。汇总会按断点恢复位置拼接各次尝试的评估曲线。训练进度可同时核对 `latest_checkpoint.json` 的 `envstep` 和 `train_iter`。

```bash
repo=/mnt/workspace/orien/code/LightZero
runs_root="$repo/data_unizero_20261130_h100/h100-2"
cd "$runs_root/runs/control/source"
PYTHONPATH="$PWD" /root/conda_envs/lightzero/bin/python -m zoo.atari.entry.mspacman.sweep status --root "$runs_root"
```

**继续开发**。在已有 LightZero 仓库中执行以下命令可创建独立开发目录。运行中的 `runs/<组>/source` 指向冻结提交。H100-2 使用 Python 3.10.22、PyTorch 2.6.0+cu124、DI-engine 0.5.3、Gymnasium 1.0.0、ale-py 0.10.1。新机还需 Atari ROM 和匹配的 C++ MCTS 扩展。H100-2 的登记脚本为 `/mnt/workspace/orien/code/tmp/lightzero_start_mspacman.sh`。普通 Linux 主机可使用仓库中的 `sweep prepare` 生成新任务，再用 `supervisor.py --job <任务目录>` 启动。[启动与守护入口](https://github.com/opendilab/LightZero/tree/77cb3a7d/zoo/atari/entry/mspacman)

```bash
git fetch origin refs/heads/experiment/unizero-mspacman-1130
git worktree add -b mspacman-dev ../LightZero-ms-dev FETCH_HEAD
```

**迁移数据**。Git 携带源码和本文。运行目录需另行同步。原机仍在训练时，先复制已完整落盘的断点并校验哈希。保留完整的 `runs/<组>/` 和对应源码提交，重点核对 `job.json`、`recipe.json`、`latest_checkpoint.json`、`checkpoints/` 与 `attempts/`。恢复会加载模型、目标网络、优化器和计数，再补采回放。ALE 状态和 RNG 重新初始化。原路径、`source` 链接和配置中的绝对路径需在目标机核对。历史原始证据在 H200 仓库下的 `handoff_artifacts/HANDOFF.md`、`data_unizero_20261129/validation/` 和 `data_unizero_20261130_h100/review/`。
