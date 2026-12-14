# UniZero 树搜索并行化（以 Atari Pong 为例）

[English](unizero_pong_parallel_search.md)

## 背景

UniZero 每次环境决策都要做一轮 MCTS。串行搜索对每次访问依次选边、调用世界模型和回传结果。一张 GPU 可以合批预测多个环境各自选中的边，但同一棵树要等上次回传后才能继续。让一棵树提供更多待推理请求，可以增加每批的推理量，减少小批次调用和 CPU/GPU 同步。 [串行与批量搜索入口](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/mcts_ctree.py)

Pong 示例包含固定权重的搜索计时和从零训练后的留出评估。比较时保持访问预算一致，采集 25 次、评估 50 次。

## 参考工作

Chaslot 等按并行任务在何处开始、是否共用一棵搜索树来区分三种经典方式。 [并行 MCTS 论文](https://doi.org/10.1007/978-3-540-87608-3_6)

- **LeafP（叶并行）**从同一个已选叶子出发，并行做多次 rollout（模拟对局）。
- **TreeP（树并行）**让多个模拟共享一棵搜索树，常用虚拟损失（Virtual Loss）分散在途访问。
- **RootP（根并行）**从同一局面分别建独立的搜索树，最后合并根动作统计。

**WU-UCT** 把正在执行、结果尚未返回的模拟纳入探索计数，对应下面的待完成访问。**Batch MCTS** 将多个节点的模型推理组成批次，分别管理模型输出与树统计，并讨论了 Virtual Mean 等选叶策略。 [WU-UCT](https://arxiv.org/abs/1810.11755) · [Batch MCTS](https://arxiv.org/abs/2104.04278) · [并行误差分析](https://arxiv.org/abs/2006.08785)

Lc0 利用空余批容量预取预测，Mctx 对独立的根做 `vmap`。 [Lc0](https://github.com/LeelaChessZero/lc0/blob/master/src/search/classic/search.cc) · [Mctx](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/search.py)

## 实现

两种方式都从现有搜索树收集待预测的边。每条边以「父节点的历史 token + 动作」为输入。调度器将父节点历史长度相同的请求交给同一批 GPU 推理，取回即时奖励、后继表示，以及后继的策略和价值。默认的 20-token 窗口在饱和时保留 17 个历史 token，加入动作预测转移，再拼入后继表示，用 19 个 token 计算策略和值。 [批推理与调度](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/unizero_batched_search.py) · [世界模型](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/world_model.py)

![同父预取选择 A1 并缓存 A2、A3 的预测。批量选叶预订 L1 到 L4，推理后逐叶回传。](figures/unizero_tree_search_batches.svg)

### 同父预取

宽度为 3 时，PUCT 仍逐次选边。图中选中 `A1` 且缓存未命中时，同批预测 `A1` 和同一父节点下最多两条未访问的高先验合法边 `A2`、`A3`。本次搜索扩展并回传 `A1`。其余预测按「根、父节点、动作」缓存，以后选中相应边再使用。预取可以减少推理批次，也可能多算一些最终用不到的边。 [预取调度](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/unizero_batched_search.py) · [串并行对照测试](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tests/test_unizero_sibling_search.py)

### 同树批量选叶

同树批量选叶是 **TreeP 的同步合批变体**。一轮先从共享树选出多片尚未扩展的叶子，可以来自不同的父节点和深度。宽度为 4 时，每棵树每轮的选叶数是 `min(4, 剩余访问数, 可用叶子数)`。例如，在每轮都有足够候选叶时，25 次访问分成六轮各四片和最后一轮一片。

选到图中的 `s → A → L1` 时，暂记沿途的一次待完成访问，并在同轮跳过已选的 `L1`。如果 `A` 已完成五次访问，根节点计算 `A` 的 PUCT 探索项时就使用 `5 + 1 = 6` 次。价值和归一化只使用已回传的结果。接下来可以沿 `A` 选 `L3`，也可以沿 `B` 选 `L2`。一条分支的候选叶用完后，搜索会回溯。 [C++ 选叶与回传](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/ctree/ctree_muzero/lib/cnode.cpp)

本轮推理结束后，每个选中叶子恰好扩展并回传一次。下一轮使用更新后的树，同一批内的选叶共享回传前的价值，因此批宽可能改变根访问分布。跨环境的合批仍分别记录每棵树的搜索统计。 [批次提交](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/unizero_batched_search.py)

## Pong 测试结果

### 固定权重的搜索耗时

同一卡、同一份 281,341 步权重，重放种子 733001–733006 的同一组 ALE 动作。每档预算热身 4 批后计时 64 批，共 384 个决策。每种设置交错运行两次，取总搜索耗时的中位数，覆盖选边、推理、传输和回传。

<table class="docutils">
<thead>
<tr><th scope="col">搜索方式</th><th scope="col">25 次访问</th><th scope="col">50 次访问</th></tr>
</thead>
<tbody>
<tr><td>串行</td><td>10.27 s</td><td>21.45 s</td></tr>
<tr><td>同父预取，宽度 3</td><td>3.54 s · <strong>2.90×</strong></td><td>6.62 s · <strong>3.24×</strong></td></tr>
<tr><td>同树批量选叶，宽度 2</td><td>3.10 s · <strong>3.32×</strong></td><td>5.82 s · <strong>3.68×</strong></td></tr>
<tr><td>同树批量选叶，宽度 3</td><td>2.18 s · <strong>4.71×</strong></td><td>4.30 s · <strong>4.99×</strong></td></tr>
<tr><td>同树批量选叶，宽度 4</td><td>1.77 s · <strong>5.79×</strong></td><td>3.39 s · <strong>6.33×</strong></td></tr>
</tbody>
</table>

与串行相比，同父预取宽度 3 在两档预算都有 384/384 个首选动作和 382/384 个根访问分布一致。批量选叶宽度 4 的首选动作分别有 333/384 和 362/384 个一致。

同一权重在独立种子 912031–912036 上自由对局时，串行、同父预取宽度 3 和批量选叶宽度 4 的六局均分为 **19.00、19.00、18.17**，均在单局上限前结束。后两种方式在自由对局中的每决策搜索提速为 3.70× 和 4.64×。

### 从零训练与留出复评

三组从零使用同一个训练种子 0，训练预算为 400k 决策，六局原分均值达到 19 时提前结束。每约 20k 决策按整局模式评估六局原分，单局上限 12,000 决策。预算在采集批次边界检查。

<table class="docutils">
<thead>
<tr><th scope="col">训练搜索</th><th scope="col">终点步数</th><th scope="col">终点六局均分</th></tr>
</thead>
<tbody>
<tr><td>串行</td><td>401,518</td><td>15.67</td></tr>
<tr><td>同父预取，宽度 3</td><td>340,068</td><td>19.83</td></tr>
<tr><td>同树批量选叶，宽度 4</td><td>121,251</td><td>19.00</td></tr>
</tbody>
</table>

用三组的终点断点在相同留出种子 284031–284036 上各评六局，每次决策搜索 50 次。括号内是触及单局上限的局数。

<table class="docutils">
<thead>
<tr><th scope="col">训练搜索</th><th scope="col">按训练时搜索评估</th><th scope="col">同一权重用串行复评</th></tr>
</thead>
<tbody>
<tr><td>串行</td><td>15.67（0）</td><td>同左</td></tr>
<tr><td>同父预取，宽度 3</td><td>18.50（1）</td><td>11.17（2）</td></tr>
<tr><td>同树批量选叶，宽度 4</td><td>15.00（1）</td><td>19.33（0）</td></tr>
</tbody>
</table>

同一权重可因搜索方式不同而得到不同分数。比较 checkpoint 时固定评估搜索方式、种子和单局上限，同时记录触及上限的局数。

## 复现

### 启动训练

两种批处理适用于单任务、离散动作、单观测 token 和绝对位置编码的 history TD5 配方。同树批量选叶支持单玩家环境。两项宽度默认均为 1，使用串行 C++ 搜索。每次只将一项宽度设为大于 1。在仓库根目录编译扩展后，分别运行所需的配置。训练恢复流程见长训指南。 [断点恢复](unizero_mspacman_10m_zh.md)

```bash
python setup.py build_ext --inplace
python -m zoo.atari.config.atari_unizero_config --env ALE/Pong-v5 --seed 0 --mcts-sibling-batch-size 3
python -m zoo.atari.config.atari_unizero_config --env ALE/Pong-v5 --seed 0 --mcts-leaf-batch-size 4
```

### 搜索计时与留出评估

将 `RUN_DIR` 和 `CHECKPOINT` 设为训练输出目录和断点路径，在同一张 GPU 上运行示例。串行先记录实际应用到 ALE 的动作，其余方式在同一轨迹上搜索。每次运行前 4 批用于热身，后 64 批累加至 `tree_seconds`。复现表格时交错执行两次并取中位数。 [基准脚本](https://github.com/opendilab/LightZero/blob/v0.3.0/zoo/atari/benchmarks/unizero_search.py)

```bash
(
    set -e
    search_args=(--config "$RUN_DIR/total_config.py" --checkpoint "$CHECKPOINT"
                 --device cuda --seed 733001 --max-batches 68 --warmup 4)
    for visits in 25 50; do
        trace="pong-serial-$visits.json"
        python -m zoo.atari.benchmarks.unizero_search "${search_args[@]}" \
            --simulations "$visits" --record-actions --output "$trace"

        for mode in 'prefetch-3 --width 3' 'leaf-batch-2 --leaf-width 2' \
                    'leaf-batch-3 --leaf-width 3' 'leaf-batch-4 --leaf-width 4'; do
            read -r name option width <<< "$mode"
            python -m zoo.atari.benchmarks.unizero_search "${search_args[@]}" \
                --simulations "$visits" "$option" "$width" \
                --replay-actions "$trace" --output "pong-$name-$visits.json"
        done
    done
)
```

留出评估让策略自行选动作，按局输出原分、决策数和时间截断标志。比较其他模式时使用同一断点和种子，调整 `--width` 或 `--leaf-width`。

```bash
python -m zoo.atari.benchmarks.unizero_search \
    --config "$RUN_DIR/total_config.py" --checkpoint "$CHECKPOINT" \
    --seed 284031 --simulations 50 --leaf-width 4 --output pong-leaf-batch-4-heldout.json
```
