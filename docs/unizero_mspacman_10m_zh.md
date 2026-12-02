# UniZero Atari 默认配置与 MsPacman 10M 实验

从仓库根目录启动单任务 Atari 训练。MsPacman 和 Qbert 的默认预算为一千万个环境决策步，每步重复四帧。Pong 的预算为 400k 步，六局均分达到 19 时停止。可以用 `--max-env-step` 覆盖预算。

```bash
python -m zoo.atari.config.atari_unizero_segment_config --env ALE/MsPacman-v5 --seed 0
```

## 默认的 history TD5 配方

| 环节 | 设置 |
|---|---|
| 环境与奖励 | 单帧 RGB 64×64，按命训练。训练奖励为原分 × 0.1，保留豆子、能量豆和吃鬼的相对价值。评估关闭按命终止，报告原分；Pong 单局上限为 12,000 个决策 |
| 决策与转移 | Transformer 上下文 20 个 token。采集、回放决策、奖励与后继状态预测、目标网络估值使用对齐的观测和动作历史 |
| 学习与搜索 | TD5、unroll 10、batch 256、500k 回放、replay ratio 0.1。采集和评估分别搜索 25 和 50 次。奖励与价值使用均匀平滑 0.1，策略标签使用 0.05 |
| 评估 | 每 100k 决策步六局，Pong 每 20k 步六局，在采集批次边界触发。常规评估使用固定种子。比较时报告相同预算的窗口均分以及独立训练种子 |

存储切段和环境时间截断处，最后一张真实图像可以为 TD 目标提供 bootstrap 值。真正终止时结清尾部回报。有实际奖励和真实后继帧的动作可训练奖励及下一状态预测。补齐张量长度的帧不提供监督。[回放边界测试](../lzero/mcts/tests/test_unizero_replay_boundaries.py) · [训练配置](../zoo/atari/config/atari_unizero_segment_config.py)

## 已观察到的结果

| 实验 | 相同预算下的观测 |
|---|---|
| MsPacman，seed 0 | history TD5 在 0.5M、0.6M、0.7M 的六局均分为 2,038、1,875、2,392。转移头只读取采样片段内历史的 TD5 对照为 1,680、2,622、2,435；三次评估的窗口均分分别为 2,102 和 2,246 |
| Pong，seed 0 | 同配方在 281,341 步达到六局均分 19，对照在约 0.28M 步为 5 |
| 历史 MuZero MsPacman | 5.70M 步时三局均分 3,087。同期 UniZero 旧基线在 5.90M 步六局均分 1,540。MuZero 使用四帧灰度、1M 回放、0.25 replay ratio，搜索学到的递归状态直接接受策略和价值监督 |

这组结果支持采用 history TD5 作为当前起点。MsPacman 的 10M 后半程和跨训练种子的增益仍待验证。比较 (4M, 6M]、(6M, 8M]、(8M, 10M] 的窗口均分，有助于区分持续提升与单次高分。Qbert 沿用默认配方。MsPacman 的 `mspacman_history_local` 额外测试相邻档位平滑，在数值往返测试中，标量目标 40 由 33.40 修正到 40.00。训练得分的变化仍待验证。[标量投影测试](../lzero/policy/tests/test_scalar_target_smoothing.py)

## 训练时间与显存

在约 500k 环境步，history TD5 与 MuZero 基线分别用了 23.84 和 9.40 小时。采集分别占约 4.99 和 5.78 小时，评估占 0.73 和 0.21 小时。其余时间包含回放采样、学习、保存和初始化。两者分别做了 49,730 和 124,001 次更新。

显存充足时可选择 `history_td5_fast`。它设置 `model.world_model_cfg.checkpoint_learner_context_heads=False`，保留上下文 Transformer 的前向激活供反向传播使用。三个 batch 256 的确定性配对实验中，优化前后的模型、目标网络、优化器和 CUDA 随机数状态逐字节一致。第三个 batch 的单次更新中位数由 1.45 s 降至 1.04 s，峰值张量显存由 8.6 GiB 增至 18.5 GiB。

从初评结束计时，到首次完成 200k 评估，普通版和保留激活版分别用时 9.30 h 和 7.91 h（含采集、学习、保存和评估，耗时减少 15%）。当次六局均分分别为 1,385 和 2,215。两次独立训练使用相同训练种子和配方，运行于不同 GPU，长期收益仍待 10M 曲线检验。

要单独测量树搜索对大显存配方的影响，可配对运行 `history_td5_fast` 和 `history_td5_fast_siblings`。后者将兄弟动作预取宽度设为 3。两组均保留 25/50 次采集与评估访问，按相同环境步对齐六局原分，每组预算为 10M。每个实验的总耗时须独立于固定权重的树搜索耗时报告。

在有九个合法动作的 MsPacman 上，使用保留激活版在 200,920 步的权重复测树搜索。六个相同种子（631103–631108）先热身四个批次，再测 384 个决策。宽度从 1 调到 3，25 次访问从 10.53 s 降至 3.92 s（2.69×），50 次从 20.46 s 降至 8.03 s（2.55×）。两档预算下六条动作序列分别全部匹配。另取 48 个真实 ALE 历史，在 CPU 上分别以 25/50 次访问配对，两种宽度的 96 组根访问分布均一致。

在另外六个种子（816031–816036）上，以 50 次访问跑完整局。两种宽度的逐局原分均为 1,850、2,140、2,140、2,550、2,100、1,850（平均 2,105），全部动作哈希逐局一致，六局均在上限前结束。除去热身的 24 个决策，余下 5,377 个决策的搜索耗时由 422.42 s 降至 105.18 s（4.02×）。整次训练另含 learner 更新、回放和环境时间。

Pong 支持按父节点合批预测多个动作，默认保留串行搜索。[并行选项、原理与复现方法](unizero_pong_parallel_search_zh.md)

## 复现实验与恢复

标准入口使用当前解释器和已安装的 LightZero、Atari ROM、C++ MCTS 扩展。要运行带恢复点及独立评估的实验，在专用的干净检出目录运行以下命令。不同训练种子使用不同的结果目录；同一机器上的结果目录可放在同一父目录以共享 GPU 锁。启动器在前台运行，可由进程管理器托管。

```bash
bash zoo/atari/entry/mspacman/launch.sh data_runs/seed0 history 0
python -m zoo.atari.entry.mspacman.sweep status --root data_runs/seed0
```

可将 `history` 换为 `control`、`td30`、`history_td30`、`qbert_history` 或 `mspacman_history_local`。长训结束后，MsPacman 和 Qbert 的独立评估用最终断点在 30 个预留种子上报告逐局原分。恢复时加载模型、目标网络、优化器和计数，重新采集回放。实际配置在运行目录的 `recipe.json` 和每次尝试的 `total_config.py` 中。[启动器](../zoo/atari/entry/mspacman/launch.sh) · [独立评估](../zoo/atari/entry/mspacman/heldout.py)
