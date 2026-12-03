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

## 历史、奖励和回放边界

MsPacman 单帧缺少鬼移动方向与之前的动作信息。模型读到当前观测时计算策略与价值，再接入候选动作预测这条边的即时奖励和后继。训练时策略头拟合 MCTS 访问分布，价值头拟合 TD 目标。训练监督来自回放里实际执行的动作，MCTS 用同一个预测函数比较候选动作。[世界模型](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/world_model.py) · [回放历史与转移掩码](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/buffer/game_buffer_unizero.py)

```text
同一条真实历史 h[t] = (..., o[t-1], a[t-1], o[t])
  ├─ 读到 o[t] → 策略与价值
  │               拟合搜索访问分布和 TD 目标
  └─ 追加 a[t] → 即时奖励与后继状态
                  拟合 r[t] 和真实后继 o[t+1] 的编码
```

学习更新可能清空采集端的 KV 缓存。采集器保留每个环境最近的真实观测和动作，清缓存后用当前网络重建历史。固定权重诊断中，未重建时同一根的输入从 19 个 token 缩到 3 个，策略先验的总变差距离为 0.209。[采集历史维护](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/policy/unizero.py)

两类监督有各自的有效条件。一次真实动作带来的奖励和末帧可训练转移头，末帧也可能给较早位置提供 TD bootstrap。padding 只补张量形状。

```text
如果 t 是片段自有动作，且存在真实奖励 r[t] 和真实观测 o[t+1]
    监督 reward(h[t], a[t]) 和 next_state(h[t], a[t])

如果 5 步内遇到真实终止（按命训练时包括丢命）
    TD 目标 = 到终止为止的折扣奖励和
否则如果有 5 步真实奖励及 o[t+5]
    TD 目标 = 5 步折扣奖励和 + γ^5 × V_target(h[t+5])
否则
    掩蔽该位置的价值监督
```

存储切段与时间截断使用后继可用性判断。真实终止结清回报，跨生命的重置观测属于下一段。旧的 unroll + TD 固定预留规则会漏掉部分片尾真实样本。奖励方面，MsPacman 的分值大小能区分吃豆与吃鬼，符号裁剪会合并这些事件。Pong 的一次得失分本身只有 −1、0、+1，且按命开关对它的训练协议影响较小。[回放入库与 bootstrap](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/buffer/game_buffer.py) · [边界回归测试](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tests/test_unizero_replay_boundaries.py)

## 截至 2026-12-03 的同预算结果

<table class="docutils">
<thead>
<tr><th scope="col">MsPacman 设置</th><th scope="col">共同窗口</th><th scope="col">六局原分的窗口均值</th></tr>
</thead>
<tbody>
<tr><td>原片段决策历史 / 对齐决策历史</td><td>3.2–3.8M</td><td>1,441 / <strong>2,078</strong></td></tr>
<tr><td>原分/10 TD5 / 原分/10 TD15</td><td>1.0–1.4M</td><td><strong>2,102</strong> / 1,383</td></tr>
<tr><td>裁剪奖励 TD5 / 裁剪奖励 TD15</td><td>1.0–1.4M</td><td>967 / 840</td></tr>
<tr><td>TD5 control / TD5 history</td><td>0.5–0.9M</td><td>2,104 / <strong>2,210</strong></td></tr>
<tr><td>fast 串行 / fast 同父预取宽度 3</td><td>0.5–0.9M</td><td><strong>2,986</strong> / <strong>2,882</strong></td></tr>
<tr><td>history TD5 加相邻标量平滑</td><td>0.5–0.9M</td><td>1,092</td></tr>
</tbody>
</table>

相邻平滑在数值往返测试中把标量 40 的解码结果由 33.40 校正到 40.00，实跑组在当前窗口仍然落后。TD30 的两组在 0.5–0.7M 的窗口均分为 986、1,018，对应 TD5 组为 2,246、2,102。较弱组已停在可恢复断点。已有较长期数据的对齐决策历史组在 3.8M 为 2,187，原分/10 TD5 在 1.8M 为 2,398。窗口结果来自单个训练种子，后续仍需看 4–6M、6–8M、8–10M 三段和独立种子。[标量投影测试](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/policy/tests/test_scalar_target_smoothing.py)

Qbert 的 history TD5 在 0.5M、0.7M、0.9M 分别为 **9,950、15,075、15,067**。同批 MuZero MsPacman 基线到 0.5M 用时约 9.4 h，2.7M 的三局均分为 1,857。历史 MuZero 另一条曲线在 5.70M 为三局均分 3,087。MuZero 使用四帧灰度、1M 回放、0.25 replay ratio，递归预测状态直接接受策略与价值监督。对比分数时保留各自的帧栈、更新预算和评估局数。

## 学习与树搜索提速

保留激活的 fast 配方设置 `model.world_model_cfg.checkpoint_learner_context_heads=False`。三个 batch 256 的确定性配对中，模型、目标网络、优化器和 CUDA 随机数状态逐字节一致。第三个 batch 的更新中位数由 1.45 s 降至 1.04 s，峰值张量显存由 8.6 GiB 增至 18.5 GiB。原 history、fast 串行和 fast 同父预取到 500k 评估分别用时 **23.8、20.2、17.0 h**，含采集、更新、评估和保存。在普通 history 到 500k 的约 23.8 h 中，采集占 4.99 h，评估占 0.73 h。其余包含回放、更新、保存及初始化。关闭激活重算解决的是 learner 开销，搜索合批另缩短采集和评估中的树搜索。

在 200,920 步的相同 MsPacman 权重上，预取宽度 3 的六局独立评估均分为 2,105，与串行逐局得分和动作哈希一致，按每决策计的树搜索提速为 4.02×。新的并发选叶宽度 4 使用真实回传加待完成访问计数。短测在各自同卡重放种子 2261101–2261106 的动作，热身 4 批后每档计时 192 个决策，串行在候选前后各测一次取均值。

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

三款游戏均核对了每根完整提交 25/50 次访问。Breakout 取自未训练权重的短轨迹，六个种子的前 160 次决策都选了 NOOP。该次长训从零步 checkpoint 恢复后直接采集，首次正式评估安排在 100k 步。三组首个非零 checkpoint 均已在 CPU 上加载，核对了模型、目标网络、优化器和计数。完整 10M 学习曲线和总训练时间仍在积累。[并行搜索原理与测量命令](unizero_pong_parallel_search_zh.md)

## 复现实验与恢复

在仓库根目录运行。串行使用默认宽度 1。并发示例可换成 `ALE/Qbert-v5` 或 `ALE/Breakout-v5`。`--retain-context-activations` 可在 GPU 显存足够时减少 learner 重算。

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
