# UniZero Pong 的树内并行搜索

两个并行选项都适用于单任务、离散动作、单观测 token 和绝对位置编码的 history TD5 配方。两项宽度默认均为 1，走原 C++ 搜索和 KV 缓存。每次只启用一项。重新编译 Cython 扩展后，从仓库根目录运行下列命令。

```bash
python setup.py build_ext --inplace
python -m zoo.atari.config.atari_unizero_config --env ALE/Pong-v5 --seed 0 --mcts-sibling-batch-size 3
python -m zoo.atari.config.atari_unizero_config --env ALE/Pong-v5 --seed 0 --mcts-leaf-batch-size 4
```

- **同父节点预测预取**由 `policy.mcts_sibling_batch_size` 控制。PUCT 选中的边缺少预测时，同批预测该父节点下先验最高的其他未访问合法动作。结果按「根、父节点、动作」缓存。每棵树仍逐次选边和回传，预取可能增加模型预测的边数。
- **同树并发选叶**由 `policy.mcts_leaf_batch_size` 控制。每棵树先预订最多指定数量的不同叶子，用已完成访问加未完成访问计算 PUCT 的探索项。Q 和价值归一化使用已回传的结果。分支中的候选叶用完后回溯，本轮可用叶用完便推理并提交当前批次。每个选中叶在推理成功后扩展并回传一次。现阶段支持单玩家环境，访问分布可能随批宽改变。[C++ 选叶与回传](../lzero/mcts/ctree/ctree_muzero/lib/cnode.cpp)

两种方式都按历史长度合并不同树的请求，预测奖励、后继、策略和值。采集和评估分别提交 25 和 50 次访问。[调度与模型调用](../lzero/mcts/tree_search/unizero_siblings.py) · [串并行对照测试](../lzero/mcts/tests/test_unizero_sibling_search.py)

20-token 上下文饱和时，父节点保留 17 个 token；拼入动作后预测奖励和后继，拼入预测后继后用 19 个 token 计算策略和值，随后裁回 17 个。批次宽度和兄弟动作均不改变这个窗口。[世界模型](../lzero/model/unizero_world_models/world_model.py)

## 方案依据

LightZero 社区曾讨论 GPU 适合加速树搜索的哪些部分，并引用了同一篇知乎文章。下面区分跨根并行、树内并行选叶和预测预取。[LightZero #285](https://github.com/opendilab/LightZero/issues/285) · [知乎原文](https://zhuanlan.zhihu.com/p/688093451)

| 工作 | 对这里的启示 |
|---|---|
| Mctx 对独立根做 `vmap`，依次推进每次模拟 | 现有 UniZero 也已经跨根合批。Pong 只有六个评估根，批量还能来自同一棵树的多个动作。[Mctx 搜索代码](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/search.py) |
| WU-UCT 记录尚未完成的访问，Batch MCTS 比较了 virtual mean 等选叶方法 | 本实现将 WU-UCT 的未完成访问计数映射到 PUCT 的探索项，并用 UniZero 推理估值。同批选叶会改变访问分布，因此单独评估回报。[WU-UCT](https://arxiv.org/abs/1810.11755) · [开源实现](https://github.com/liuanji/WU-UCT) · [并行误差分析](https://arxiv.org/abs/2006.08785) · [Batch MCTS](https://arxiv.org/abs/2104.04278) |
| Lc0 的经典搜索用空余批容量预取网络结果，开发者也公开比较过批大小与碰撞对棋力的影响 | 可以把预测缓存与树统计分开。对于 UniZero，同一 latent 经不同历史到达时可能产生不同预测，缓存必须按树边区分。[Lc0 实现](https://github.com/LeelaChessZero/lc0/blob/master/src/search/classic/search.cc) · [对局测试](https://lczero.org/dev/wiki/batchsize---node-collisions-testing/) |
| 自适应 DNN-MCTS 比较 CPU 树并行和 CPU/GPU 之间的批大小；MCTS-NC 将选择、扩展、模拟、回传都搬上 GPU | 前者说明需要在目标硬件上测整次搜索，后者在 Connect4、Gomoku 上使用廉价模拟。这里保留现有 C++ 树，优先合批 Transformer 推理。[自适应并行](https://arxiv.org/abs/2310.05313) · [MCTS-NC 论文](https://doi.org/10.1016/j.softx.2025.102139) · [开源实现](https://github.com/pklesk/mcts_numba_cuda) |
| 2026 年的 Particle MCTS 将策略改进分解为适合 GPU 的并行粒子计算 | 它提供另一种扩展搜索预算的方法，也改变了搜索策略，需要单独验证训练目标和回报。[Particle MCTS](https://arxiv.org/abs/2605.08982) |

## Pong 搜索实测

使用原 history TD5 在 281,341 步的权重、六个固定种子（733001–733006）和同一张 GPU。每种设置先热身 4 批，再计时 64 批，共 384 个决策。50 次预算先串行后并行，25 次预算顺序相反。两档预算分别对照时，六个环境各自的全部 68 步动作哈希均相同。

| 每根访问预算 | 宽度 1 总搜索时间 | 宽度 3 总搜索时间 | 搜索吞吐提升 |
|---:|---:|---:|---:|
| 25 | 24.25 s | 8.13 s | 2.98× |
| 50 | 47.30 s | 14.44 s | 3.28× |

在 50 次预算下，同一历史窗口推理只预测实际选中的动作时，64 批耗时 24.27 s；打开兄弟预取后为 14.44 s。以上两档均以确定性评估轨迹计时。采集阶段还包含根噪声、环境交互与回放写入，训练阶段另有 learner 耗时。

另取六个独立种子（912031–912036），在另一张卡上对同一断点运行 50 次访问。两种模式的逐局回报均为 **19、19、17、20、20、19**，六局长度逐一相同，每局 1,843–2,058 个决策，均在上限前结束。跳过热身的 24 个决策后，搜索耗时从 **1,051.52 s 降至 283.96 s（3.70×）**。四局的全部动作哈希一致，另两局存在动作差异。批量推理的浮点差异可影响近似平分的选边。采集时，C++ 遍历按时钟初始化平局选择的随机数；即使训练 seed 相同，串并行也可能采到不同轨迹。

### 同一卡固定轨迹复测

使用相同 281,341 步权重和 ALE 动作序列，在一张 GPU 上对每种模式和预算交错复测两次。每次热身 4 批，计时 64 批。表中为 384 个决策的搜索耗时中位数，粗体为相对串行的吞吐倍数。

| 模式 | 25 次访问 | 50 次访问 |
|---|---:|---:|
| 串行 | 10.27 s | 21.45 s |
| 预取宽度 3 | 3.54 s · **2.90×** | 6.62 s · **3.24×** |
| 并发选叶宽度 2 | 3.10 s · **3.32×** | 5.82 s · **3.68×** |
| 并发选叶宽度 3 | 2.18 s · **4.71×** | 4.30 s · **4.99×** |
| 并发选叶宽度 4 | 1.77 s · **5.79×** | 3.39 s · **6.33×** |

与串行配对时，预取宽度 3 在两档预算的首选动作均为 384/384 相同，根访问分布均为 382/384 相同。并发宽度 4 的首选动作分别有 333/384 和 362/384 相同。

用相同权重在种子 912031–912036 上自由对局，串行得分为 19、19、17、20、20、19，并发宽度 4 为 17、17、18、18、19、20。六局均分为 **19.00 / 18.17**，没有触及时间上限。并发组打了更多决策，按每决策计，搜索耗时由 **77.05 ms 降到 16.60 ms（4.64×）**。宽度 4 通过固定权重筛选，进入从零训练对照。

### 学习曲线

复现学习曲线可使用以下带断点恢复的实验。三组都每 20k 决策评估六局，评估关闭按命终止，每局最多 12,000 个决策。达到上限时以当时原分计入均值，平局附近的截断分可能来自长时间相持。新日志的 `episode_decisions` 和 `time_limit_truncated` 逐局记录长度和截断标志。六局均分达到 19 或训练达到 400k 决策时停止。

分别在三个终端启动，每组使用一张 GPU。并发选叶也可用 `pong_history_leaves2` 或 `pong_history_leaves3`。

```bash
bash zoo/atari/entry/mspacman/launch.sh data_runs/pong pong_history 0
bash zoo/atari/entry/mspacman/launch.sh data_runs/pong pong_history_siblings 0
bash zoo/atari/entry/mspacman/launch.sh data_runs/pong pong_history_leaves4 0
```

从零训练的首个 60k 窗口（seed 0）内，宽度 1 在 20k、40k、60k 的六局均分为 −16.50、−14.17、−0.83，宽度 3 为 −19.33、−0.33、+0.17。窗口均分分别为 −10.50 和 −6.50。宽度 3 的 60k 评估中六局都达到 12,000 步上限，宽度 1 有一局达到上限。判断学习进度还需比较后续高分里程碑和独立种子评估。

## 复现比较

用同一份 `total_config.py`、同一训练断点和种子，在同一卡上计时 68 批中的后 64 批。先记录串行策略实际应用到 ALE 的动作，再让各模式对相同观测与动作历史做完整搜索。计时覆盖选边、推理、传输和回传。以自由动作完成六局时，去掉 `--max-batches`、`--record-actions` 和 `--replay-actions`，使用不同种子并逐局检查原分和截断标志。真实学习曲线从零训练，按决策步比较六局原分。

```bash
for visits in 25 50; do
    python -m zoo.atari.entry.benchmark_unizero_search \
        --config "$RUN/total_config.py" --checkpoint "$CHECKPOINT" \
        --simulations "$visits" --seed 733001 --max-batches 68 --record-actions \
        --output "pong-serial-$visits.json"
    for mode in '--width 3' '--leaf-width 2' '--leaf-width 3' '--leaf-width 4'; do
        read -r option width <<< "$mode"
        python -m zoo.atari.entry.benchmark_unizero_search \
            --config "$RUN/total_config.py" --checkpoint "$CHECKPOINT" "$option" "$width" \
            --simulations "$visits" --seed 733001 --max-batches 68 \
            --replay-actions "pong-serial-$visits.json" --output "pong${option}-$width-$visits.json"
    done
done
```
