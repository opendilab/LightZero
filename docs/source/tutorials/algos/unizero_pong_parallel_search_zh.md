# UniZero Pong 的树内并行搜索

两个并行选项都适用于单任务、离散动作、单观测 token 和绝对位置编码的 history TD5 配方。两项宽度默认均为 1，走原 C++ 搜索和 KV 缓存。每次只启用一项。重新编译 Cython 扩展后，从仓库根目录运行下列命令。

```bash
python setup.py build_ext --inplace
python -m zoo.atari.config.atari_unizero_config --env ALE/Pong-v5 --seed 0 --mcts-sibling-batch-size 3
python -m zoo.atari.config.atari_unizero_config --env ALE/Pong-v5 --seed 0 --mcts-leaf-batch-size 4
```

- **同父节点预测预取**由 `policy.mcts_sibling_batch_size` 控制。PUCT 选中的边缺少预测时，同批预测该父节点下先验最高的其他未访问合法动作。结果按「根、父节点、动作」缓存。每棵树仍逐次选边和回传，预取可能增加模型预测的边数。
- **同树并发选叶**由 `policy.mcts_leaf_batch_size` 控制。每棵树先预订最多指定数量的不同叶子，用已完成访问加未完成访问计算 PUCT 的探索项。Q 和价值归一化使用已回传的结果。分支中的候选叶用完后回溯，本轮可用叶用完便推理并提交当前批次。每个选中叶在推理成功后扩展并回传一次。现阶段支持单玩家环境，访问分布可能随批宽改变。[C++ 选叶与回传](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/ctree/ctree_muzero/lib/cnode.cpp)

```text
同父预取
  PUCT 选一条边 → 合批预测选中边和同父备选边
                   ├─ 选中边回传 → 再选下一条边
                   └─ 备选预测入缓存 → 被选中时复用

同树并发选叶
  PUCT 用待完成计数连续预订不同叶子
    → 合批推理这一轮选中的叶子
    → 按选叶顺序扩展并逐条回传 → 开始下一轮
```

两种方式都按历史长度合并不同树的请求，预测奖励、后继、策略和值。采集和评估分别提交 25 和 50 次访问。[调度与模型调用](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/unizero_batched_search.py) · [串并行对照测试](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tests/test_unizero_sibling_search.py)

20-token 上下文饱和时，父节点保留 17 个 token。拼入动作后预测奖励和后继，再拼入预测的后继，用 19 个 token 计算策略和值，随后裁回 17 个。两种批处理方式都用这个历史窗口。[世界模型](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/world_model.py)

## 方案依据

LightZero 社区曾讨论 GPU 适合加速树搜索的哪些部分，并引用了同一篇知乎文章。下面区分跨根并行、树内并行选叶和预测预取。[LightZero #285](https://github.com/opendilab/LightZero/issues/285) · [知乎原文](https://zhuanlan.zhihu.com/p/688093451)

<table class="docutils">
<thead>
<tr><th scope="col">工作</th><th scope="col">对这里的启示</th></tr>
</thead>
<tbody>
<tr><td>Mctx 对独立根做 <code>vmap</code>，依次推进每次模拟</td><td>现有 UniZero 也已经跨根合批。Pong 只有六个评估根，批量还能来自同一棵树的多个动作。<a href="https://github.com/google-deepmind/mctx/blob/main/mctx/_src/search.py">Mctx 搜索代码</a></td></tr>
<tr><td>WU-UCT 记录尚未完成的访问，Batch MCTS 比较了 virtual mean 等选叶方法</td><td>本实现将 WU-UCT 的未完成访问计数映射到 PUCT 的探索项，并用 UniZero 推理估值。同批选叶会改变访问分布，因此单独评估回报。<a href="https://arxiv.org/abs/1810.11755">WU-UCT</a> · <a href="https://github.com/liuanji/WU-UCT">开源实现</a> · <a href="https://arxiv.org/abs/2006.08785">并行误差分析</a> · <a href="https://arxiv.org/abs/2104.04278">Batch MCTS</a></td></tr>
<tr><td>Lc0 的经典搜索用空余批容量预取网络结果，开发者也公开比较过批大小与碰撞对棋力的影响</td><td>可以把预测缓存与树统计分开。对于 UniZero，同一 latent 经不同历史到达时可能产生不同预测，缓存必须按树边区分。<a href="https://github.com/LeelaChessZero/lc0/blob/master/src/search/classic/search.cc">Lc0 实现</a> · <a href="https://lczero.org/dev/wiki/batchsize---node-collisions-testing/">对局测试</a></td></tr>
<tr><td>自适应 DNN-MCTS 比较 CPU 树并行和 CPU/GPU 之间的批大小；MCTS-NC 将选择、扩展、模拟、回传都搬上 GPU</td><td>前者说明需要在目标硬件上测整次搜索，后者在 Connect4、Gomoku 上使用廉价模拟。这里保留现有 C++ 树，优先合批 Transformer 推理。<a href="https://arxiv.org/abs/2310.05313">自适应并行</a> · <a href="https://doi.org/10.1016/j.softx.2025.102139">MCTS-NC 论文</a> · <a href="https://github.com/pklesk/mcts_numba_cuda">开源实现</a></td></tr>
<tr><td>2026 年的 Particle MCTS 将策略改进分解为适合 GPU 的并行粒子计算</td><td>它提供另一种扩展搜索预算的方法，也改变了搜索策略，需要单独验证训练目标和回报。<a href="https://arxiv.org/abs/2605.08982">Particle MCTS</a></td></tr>
</tbody>
</table>

## Pong 搜索实测

用 seed 0 的 history TD5 在 281,341 步的固定权重，在同一张卡上重放相同的 ALE 轨迹。每档预算使用 6 个环境种子（733001–733006），热身 4 批后计时 64 批，共 384 个决策。各模式交错测两次，表中取搜索耗时中位数。

<table class="docutils">
<thead>
<tr><th scope="col">模式</th><th scope="col">25 次访问</th><th scope="col">50 次访问</th></tr>
</thead>
<tbody>
<tr><td>串行</td><td>10.27 s</td><td>21.45 s</td></tr>
<tr><td>预取宽度 3</td><td>3.54 s · <strong>2.90×</strong></td><td>6.62 s · <strong>3.24×</strong></td></tr>
<tr><td>并发选叶宽度 2</td><td>3.10 s · <strong>3.32×</strong></td><td>5.82 s · <strong>3.68×</strong></td></tr>
<tr><td>并发选叶宽度 3</td><td>2.18 s · <strong>4.71×</strong></td><td>4.30 s · <strong>4.99×</strong></td></tr>
<tr><td>并发选叶宽度 4</td><td>1.77 s · <strong>5.79×</strong></td><td>3.39 s · <strong>6.33×</strong></td></tr>
</tbody>
</table>

相对串行，预取宽度 3 在两档预算分别有 384/384 个首选动作、382/384 个根访问分布一致。并发宽度 4 的首选动作分别有 333/384 和 362/384 个一致。并发批宽改变了 PUCT 在回传之间的选边次序。采集还会加入根噪声，并按时钟初始化平局选择的随机数。

固定同一权重，在独立种子 912031–912036 上自由对局，串行、预取宽度 3 和并发宽度 4 的六局均分为 **19.00、19.00、18.17**，均未触及上限。分别配对计时，预取和并发宽度 4 的每决策搜索提速为 3.70× 和 4.64×。预取与串行六局结果逐局相同，有四局的全部动作哈希一致。

## 三组从零训练和留出复评

截至 2026-12-03，三组都完成了 seed 0 的训练。每 20k 环境决策评估六局原分，评估关闭按命终止，单局上限为 12,000 决策。六局均分达到 19 或训练达到 400k 决策时结束。

<table class="docutils">
<thead>
<tr><th scope="col">训练搜索</th><th scope="col">首次均分 ≥15</th><th scope="col">首次均分 ≥19</th><th scope="col">终点步数</th><th scope="col">终点六局均分</th></tr>
</thead>
<tbody>
<tr><td>串行</td><td>201,551</td><td>—</td><td>401,518</td><td>15.67</td></tr>
<tr><td>预取宽度 3</td><td>260,083</td><td>340,068</td><td>340,068</td><td>19.83</td></tr>
<tr><td>并发选叶宽度 4</td><td>121,251</td><td>121,251</td><td>121,251</td><td>19.00</td></tr>
</tbody>
</table>

在 80k、100k、120k 三个共同评估点，串行、预取和并发的窗口均分分别为 5.44、10.44、10.00。预取组在 180–240k 窗口出现回落。串行全程最高为 18.33。

用终点 checkpoint 在同一组留出种子 284031–284036 上各评六局，搜索预算均为 50。括号为触及单局上限的局数。

<table class="docutils">
<thead>
<tr><th scope="col">训练搜索</th><th scope="col">按训练模式评估</th><th scope="col">同权重改用串行评估</th></tr>
</thead>
<tbody>
<tr><td>串行</td><td>15.67（0）</td><td>同左</td></tr>
<tr><td>预取宽度 3</td><td>18.50（1）</td><td>11.17（2）</td></tr>
<tr><td>并发选叶宽度 4</td><td>15.00（1）</td><td>19.33（0）</td></tr>
</tbody>
</table>

串行的六局原分为 19、14、16、17、14、14。按各自训练模式评估，预取和并发的均分差为 +2.83 和 −0.67，两组都在预设的 3 分容许差值内。按共同达到 19 的验收条件，此次收敛比较仍未定论。

并发宽度 4 的原搜索有一局相持到上限，计入原分 −1。同一权重改用串行后，该种子得 19。预取权重在串行复评时有两局截断。逐局记录搜索模式和截断数，有助于解释同一权重在两种评估中的分差。

复现学习曲线时，用开头的命令启动两组并行训练。串行组省略宽度选项。断点恢复方式见同目录的长训指南。[训练与恢复](unizero_mspacman_10m_zh.md)

## 复现比较

将 `RUN_DIR` 和 `CHECKPOINT` 设为训练输出目录和断点路径。以下命令在同一卡上计时 68 批中的后 64 批。串行先记录实际应用到 ALE 的动作，各模式再按同一轨迹做完整搜索。计时覆盖选边、推理、传输和回传。也可使用同一工具比较其他 Atari 游戏。[基准脚本](https://github.com/opendilab/LightZero/blob/v0.3.0/zoo/atari/benchmarks/unizero_search.py)

```bash
for visits in 25 50; do
    python -m zoo.atari.benchmarks.unizero_search \
        --config "$RUN_DIR/total_config.py" --checkpoint "$CHECKPOINT" \
        --simulations "$visits" --seed 733001 --max-batches 68 --record-actions \
        --output "pong-serial-$visits.json"
    for mode in '--width 3' '--leaf-width 2' '--leaf-width 3' '--leaf-width 4'; do
        read -r option width <<< "$mode"
        python -m zoo.atari.benchmarks.unizero_search \
            --config "$RUN_DIR/total_config.py" --checkpoint "$CHECKPOINT" "$option" "$width" \
            --simulations "$visits" --seed 733001 --max-batches 68 \
            --replay-actions "pong-serial-$visits.json" --output "pong${option}-$width-$visits.json"
    done
done
```

以下留出评估让策略自行选择动作，按局输出原分、决策数与时间截断标志。比较其他模式时使用同一断点和种子，指定对应的 `--width` 或 `--leaf-width`。

```bash
python -m zoo.atari.benchmarks.unizero_search \
    --config "$RUN_DIR/total_config.py" --checkpoint "$CHECKPOINT" \
    --seed 284031 --simulations 50 --leaf-width 4 --output pong-leaves4-heldout.json
```
