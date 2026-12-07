# UniZero Atari 长训与 MsPacman 10M 实验

单任务 Atari 使用 history TD5 配方。MsPacman、Qbert 和 Breakout 的预算为 10M 环境决策步，每个决策重复四帧。Pong 的预算为 400k，六局均分达到 19 时停止。[训练配置](https://github.com/opendilab/LightZero/blob/v0.3.0/zoo/atari/config/atari_unizero_segment_config.py)

## 默认的 history TD5 配方

<table class="docutils">
<thead>
<tr><th scope="col">环节</th><th scope="col">设置</th></tr>
</thead>
<tbody>
<tr><td>环境与奖励</td><td>单帧 RGB 64×64，按命训练。训练奖励为游戏原分 × 0.1，保留豆子、能量豆和吃鬼的奖励差异</td></tr>
<tr><td>决策与转移</td><td>20-token Transformer 窗口。采集、学习和目标网络使用真实观测与动作历史</td></tr>
<tr><td>学习</td><td>TD5、unroll 10、batch 256、500k 回放、replay ratio 0.1。奖励与价值用均匀平滑 0.1，策略用 0.05</td></tr>
<tr><td>搜索与评估</td><td>采集 25 次、评估 50 次访问。使用固定种子评估六局原分，在采集批次边界触发。常规间隔为 100k 决策。Pong 为 20k 决策，每局上限 12,000 决策</td></tr>
</tbody>
</table>

## 长训修复

### 让训练和搜索看到相同的历史

MsPacman 的一帧能看到鬼在哪里，连续帧才能帮助模型判断它往哪走。为了让同一个状态在采集、搜索和训练时尽量有相同的含义，UniZero 从真实观测与动作重建 Transformer 的历史窗口。学习更新后，采集器用新权重重建清空的 KV 缓存。在固定权重的诊断中，省略重建会使同一根的输入从 19 个 token 缩到 3 个，前后策略先验的总变差距离为 0.209。[采集历史维护](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/policy/unizero.py)

MsPacman 的 `control` 与 `history` 对照使用同一版本。两组都有采集历史恢复、策略与价值头的回放历史，以及 TD bootstrap 的历史。唯一的配置差异是 `learner_transition_context`。在 `control` 里，奖励与后继头仍读采样片段内部的前缀，片段开头能看到的历史较短。`history` 让这两个头也读与在线搜索对齐的历史，再接上回放中实际执行的动作。这样搜索用候选动作预测这条边时，输入格式与训练一致。[历史窗口实现](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/reanalysis_context.py) · [回放历史与转移掩码](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/buffer/game_buffer_unizero.py)

```text
真实历史 h[t] = (..., o[t-1], a[t-1], o[t])
  ├─ 两组    读对齐窗口末尾的 o[t]     → 策略和价值（拟合 MCTS 访问分布与 TD 目标）
  ├─ control 片段内前缀 + a[t]        → 即时奖励和后继
  └─ history 取 h[t] 的在线窗口 + a[t] → 即时奖励和后继
```

### 片尾监督和奖励尺度

`history` 的转移掩码要求动作属于本片段，同时存在真实奖励和下一帧。即使下一帧是本局最后一帧，仍可用它训练前一步的转移。TD5 的有效条件独立计算。末帧若来自非终止切段，也可以为五步前的位置提供 bootstrap，也就是用目标网络估计后续回报。补齐张量的占位项会被掩蔽。

```text
如果 t 是片段自有动作，且存在真实奖励 r[t] 和真实观测 o[t+1]
    用 r[t] 监督 reward(h[t], a[t])
    用 o[t+1] 的编码监督 next_state(h[t], a[t])

如果 5 步内遇到终止（按命训练时包括丢命）
    TD 目标 = 到终止为止的折扣奖励和
否则如果有 5 步真实奖励及 o[t+5]
    TD 目标 = 5 步折扣奖励和 + γ^5 × V_target(h[t+5])
否则
    掩蔽该位置的价值监督
```

存储切段与时间截断按真实后继的可用性判断。旧的规则固定预留 unroll + TD 步，会漏掉片尾一部分可训练样本。按命训练时，丢命结清本段回报，下一条命的重置观测进入新段。奖励方面，原分乘 0.1 保留了吃豆和吃鬼的分值差异。符号裁剪会把这些正奖励都变成 +1。Pong 的每次得失分本身只有 −1、0、+1。[回放入库与 bootstrap](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/buffer/game_buffer.py) · [边界回归测试](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tests/test_unizero_replay_boundaries.py)

## `fast`、`siblings` 和 `leaves4`

`fast` 用 `--retain-context-activations` 将 `checkpoint_learner_context_heads` 设为 `False`。学习端保留历史窗口前向计算的 Transformer 激活，反向传播直接复用，减少重算。三次固定 batch 的配对更新后，模型、目标网络、优化器和 CUDA 随机数状态逐字节一致。第三个 batch 有 256 条样本，更新耗时中位数由 **1.45 s 降至 1.04 s**，峰值张量显存由 **8.6 GiB 升至 18.5 GiB**。长训的 `fast` 版本还包含允许非终止片尾观测参与 bootstrap 的修复。单步配对测出了保留激活的提速，同步数的长训分差则涉及多项改动。[激活保留实现](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/reanalysis_context.py) · [片尾回归测试](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tests/test_unizero_replay_boundaries.py)

- **`history_td5_fast_siblings`** 在 `fast` 上启用 `--mcts-sibling-batch-size 3`。一次选中一条边，并顺手预测同父节点下最多两条候选边。选中的边立即回传，其余预测留在缓存，等 PUCT 真正选中对应边时再用。
- **`leaves4`** 使用 `--mcts-leaf-batch-size 4`。同一棵树先选出最多四个不同叶子，并暂记沿途访问，再把父节点历史和动作合成批次推理。推理完成后，每个入批叶子都回传一次。采集 25 次、评估 50 次的总预算保持不变。[树搜索图与并行 MCTS 分类](unizero_pong_parallel_search_zh.md)

从 0 步评估到 500k 评估，`history`、串行 `fast` 和 `fast_siblings` 分别用时 **23.8、20.2、17.0 h**，含采集、更新、期间评估和保存。普通 `history` 的采集和评估分别占 4.99 h 和 0.73 h。保留激活减少学习端耗时，搜索合批减少采集和评估中的树搜索耗时。

在 200,920 步的同一份 MsPacman 权重上，预取宽度 3 的独立六局均分为 2,105，与串行逐局得分和动作哈希一致，每次决策的树搜索提速 4.02×。下表为并发宽度 4 的固定轨迹短测。各游戏分别在同一张卡上重放对应种子 2261101–2261106 的动作，热身 4 批后计时 192 个决策。串行在候选前后各测一次并取均值。

<table class="docutils">
<thead>
<tr><th scope="col">游戏及固定权重</th><th scope="col">25 次访问提速</th><th scope="col">50 次访问提速</th><th scope="col">50 次时首选动作一致</th></tr>
</thead>
<tbody>
<tr><td>MsPacman，1.15M</td><td>5.44×</td><td>7.46×</td><td>186/192</td></tr>
<tr><td>Qbert，0.95M</td><td>5.45×</td><td>5.91×</td><td>190/192</td></tr>
<tr><td>Breakout，零步</td><td>5.43×</td><td>6.89×</td><td>192/192</td></tr>
</tbody>
</table>

三款游戏均核对了每根完整提交 25/50 次访问。Breakout 的短测使用未训练权重，六个种子的前 160 次决策都选了 NOOP。复现表中的短测时，使用对应游戏的配置与权重，设 `--seed 2261101 --max-batches 36 --warmup 4`，取六个环境各 32 个决策。[固定权重测量命令](unizero_pong_parallel_search_zh.md)

## 截至 2026-12-07 的训练结果

MsPacman 四组均为训练 seed 0。每 100k 环境决策步评估六局完整游戏，记录游戏原分。1.6–2.5M 的共同窗口取十个评估点的均值。最新进度来自 2026-12-07 13:15 UTC 的快照，评估在采集批次结束后触发。

<table class="docutils">
<thead>
<tr><th scope="col">MsPacman 设置</th><th scope="col">训练步数</th><th scope="col">最近评估步数</th><th scope="col">最近六局均分</th><th scope="col">1.6–2.5M 均分</th></tr>
</thead>
<tbody>
<tr><td><code>control</code></td><td>3,050,192</td><td>3,000,802</td><td>2,676.67</td><td>2,740.67</td></tr>
<tr><td><code>history</code></td><td>2,683,099</td><td>2,600,274</td><td>3,588.33</td><td>3,273.33</td></tr>
<tr><td><code>fast</code></td><td>2,589,495</td><td>2,500,053</td><td>5,006.67</td><td><strong>4,456.83</strong></td></tr>
<tr><td><code>fast_siblings</code>（已停）</td><td>2,551,250</td><td>2,500,812</td><td>3,753.33</td><td>3,827.17</td></tr>
</tbody>
</table>

其他长训的最近记录如下。分数均为游戏原分。

- **MsPacman `leaves4`** 停在 1,552,866 步的可恢复断点。在 0.6–1.5M 共同窗口均分为 2,996.7，同窗口串行 `fast` 为 3,391.0。
- **Qbert `history`** 到 2,133,643 步，2,100,641 步的六局均分为 13,708.33，已测最高为 15,708.33。`leaves4` 停在 1,584,089 步的可恢复断点，在 0.6–1.5M 窗口均分为 10,570.0，同窗口 `history` 为 15,005.4。
- **Breakout `leaves4`** 到约 728k 步，700,157 步的六局均分为 43.83，已测最高为 54.00。
- **MsPacman MuZero** 到 4,932,613 步，4,900,080 步的三局均分为 2,586.67。该基线使用四帧灰度、1M 回放、0.25 replay ratio，递归预测状态直接接受策略与价值监督。

这些结果来自单个训练种子和已完成的评估窗口，仍需更长曲线及独立种子来判断 10M 表现。

### 早期消融

早期 A/B 对照切换的是**策略和价值头的决策历史**。原片段历史与对齐历史在 3.2–3.8M 的窗口均分为 **1,441 / 2,079**，在 4.1–4.7M 为 **1,838 / 1,660**。上表的 `control` 与 `history` 已共同使用对齐的决策历史，切换的是转移头。

在 1.0–1.4M 的奖励与 TD 步数消融中，原分乘 0.1 的 TD5 / TD15 窗口均分为 **2,102 / 1,383**，符号裁剪的 TD5 / TD15 为 **967 / 840**。在 0.5–0.7M 窗口，TD30 的 `control` / `history` 两组均分为 986 / 1,018，TD5 两组为 2,246 / 2,102。

相邻标量平滑在数值往返测试中将标量 40 的解码结果由 33.40 校正到 40.00，对应实跑在 0.5–0.9M 窗口均分为 1,092。[标量投影测试](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/policy/tests/test_scalar_target_smoothing.py)

## 复现实验与恢复

在仓库根目录运行。串行使用默认宽度 1。开启 `--retain-context-activations` 可复现 `fast` 的激活保留设置，再加 `--mcts-sibling-batch-size 3` 即为同父预取设置。下例使用并发选叶，可将环境换成 `ALE/Qbert-v5` 或 `ALE/Breakout-v5`。

```bash
python setup.py build_ext --inplace
python -m zoo.atari.config.atari_unizero_segment_config --env ALE/MsPacman-v5 --seed 0
python -m zoo.atari.config.atari_unizero_segment_config --env ALE/MsPacman-v5 \
    --seed 0 --retain-context-activations --mcts-leaf-batch-size 4 --run-name history-td5-leaves4
```

从已训练的 learner 断点继续时，设置 `CHECKPOINT` 为断点路径，并使用原运行的训练选项。`--max-env-step` 表示累计预算。checkpoint 恢复模型、目标网络、优化器和计数，随后至少新采 10,000 个可采样转移再更新。下例为恢复后的日志指定了独立目录。

```bash
python -m zoo.atari.config.atari_unizero_segment_config --env ALE/MsPacman-v5 \
    --seed 0 --retain-context-activations --mcts-leaf-batch-size 4 \
    --resume-from "$CHECKPOINT" --max-env-step 10000000 --run-name history-td5-leaves4-resume
```

使用训练输出的 `total_config.py` 和同一 checkpoint 做留出评估。沿用训练时的并发宽度可传入 `--leaf-width 4`。默认配置每次运行六局，30 局评估可用起始种子 12260001、12260007、12260013、12260019、12260025 分组运行。[评估命令](unizero_pong_parallel_search_zh.md)
