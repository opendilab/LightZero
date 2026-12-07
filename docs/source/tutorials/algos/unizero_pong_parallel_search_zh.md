# UniZero Pong 的树内并行搜索

UniZero 为每次环境决策建一棵搜索树。串行搜索每次沿 PUCT 走到一个尚未扩展的子节点，用世界模型预测这一步，再沿路径更新访问次数和价值。已有的跨根合批可以让多个环境的搜索一起推理。下面两种选项进一步从同一棵树里凑出多条推理请求。两种选项的访问预算都保持为采集 25 次、评估 50 次。 [搜索实现](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/mcts_ctree.py)

## 预订不同叶子与合批推理

树中尚未扩展的子节点就是这里的**叶子**。每个叶子对应一条待预测的边，输入是父节点的历史 token 和走到该子节点的动作。叶子可以来自不同父节点或深度。`leaves4` 每棵树每轮的选叶数为 `min(4, 剩余访问数, 可用叶子数)`。以 25 次访问为例，如果每轮都有足够的叶子，前六轮各选四个，第七轮选一个。 [选叶与批次提交](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/unizero_batched_search.py)

![同父预取选中 A1 并缓存 A2、A3 的预测。并发选叶预订 L1 到 L4，推理后分别回传。](figures/unizero_tree_search_batches.svg)

以图中的 `L1` 为例。PUCT 选出 `s → A → L1` 后，把这条路径的待完成访问计数加一，同轮跳过已预订的 `L1`。假设 `A` 已回传 5 次，此时根节点为 `A` 计算 PUCT 探索项时会用 `5 + 1 = 6` 次访问。价值 `Q` 和价值归一化仍使用已有回传的数据。下一次选叶仍可经过 `A` 去 `L3`，也可经 `B` 去 `L2`。若遇到已用尽候选叶的分支，选叶会回溯。 [C++ 选叶与回传](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/ctree/ctree_muzero/lib/cnode.cpp)

凑齐本轮请求后，调度器按历史长度分组，把一组 `(父节点历史, 动作)` 拼成张量批次。世界模型在 GPU 上预测各条边的奖励、后继表示，以及后继的策略和价值。结果随批次一起传回 CPU，减少模型调用和同步。每个入批叶子随后扩展并回传一次，更新访问次数和值。下轮从本轮回传后的树重新选叶。同批选叶共享回传前的价值，因此并发宽度可能改变根节点的访问分布。 [批处理调度](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/unizero_batched_search.py) · [世界模型](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/world_model.py)

## 同父节点预取

`siblings` 宽度 3 时，PUCT 仍每次选一条边。选中 `A1` 且缓存未命中时，同批预测 `A1` 和同一父节点下最多两条未访问的高先验合法边 `A2`、`A3`。本轮回传 `A1`。备选预测按「根、父节点、动作」缓存，后续 PUCT 真正走到这些边时复用。这种方法减少了推理批次数，也可能预测本次搜索用不到的边。 [预取调度](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/unizero_batched_search.py) · [串并行对照测试](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tests/test_unizero_sibling_search.py)

两种批处理共用同一个历史窗口。上下文饱和时，父节点保留 17 个 token。加入动作后预测奖励和后继，再拼入预测的后继，用 19 个 token 计算策略和值，随后裁回 17 个。 [世界模型](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/world_model.py)

## 与 LeafP、TreeP、RootP 的关系

经典分类区分并行工作从哪里开始，以及各路搜索是否共用一棵树。 [Chaslot 等，2008](https://doi.org/10.1007/978-3-540-87608-3_6)

- **LeafP（叶并行）**先选中一个叶子，再从同一个叶子出发并行做多次 rollout（模拟对局）。
- **TreeP（树并行）**让多个模拟共享一棵搜索树，经典实现常用虚拟损失（Virtual Loss）降低在途路径的选择优先级。`leaves4` 是这种共享树思路的同步批处理变体。每轮依次选出不同叶子，用待完成访问计数调整 PUCT 探索项，合批推理后逐叶回传。
- **RootP（根并行）**从同一局面分别建独立的搜索树，最后合并根动作的统计。UniZero 的跨环境合批处理各环境自己的根，并分别保留各棵树的统计。

同父预取是树内的模型推理优化。它提前计算候选边的预测，每棵树仍逐次选边和回传。

## 与 WU-UCT 和 Batch MCTS 的关系

- **WU-UCT** 为正在执行、结果尚未返回的模拟记账，并让计数参与下一次 UCT 选择。UniZero 将这一思路用在 PUCT 的探索项。待完成访问改变探索计数，真实回传更新价值。 [WU-UCT 论文](https://arxiv.org/abs/1810.11755) · [开源实现](https://github.com/liuanji/WU-UCT) · [并行误差分析](https://arxiv.org/abs/2006.08785)
- **Batch MCTS** 批量推理多个状态，将模型的预测结果与搜索树统计分开，并讨论了 Virtual Mean 等启发式。UniZero 在同一棵树上用待完成访问计数选出本轮叶子，按上下文长度合批，用自己的世界模型预测每条边。 [Batch MCTS 论文](https://arxiv.org/abs/2104.04278)
- **同父预取**与 Lc0 利用空余批容量预取网络结果的思路相近。Mctx 对独立根做 `vmap`，对应 UniZero 已有的跨根合批。 [Lc0 实现](https://github.com/LeelaChessZero/lc0/blob/master/src/search/classic/search.cc) · [Lc0 批大小测试](https://lczero.org/dev/wiki/batchsize---node-collisions-testing/) · [Mctx 搜索代码](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/search.py)

自适应 DNN-MCTS、MCTS-NC 和 Particle MCTS 分别探索了 CPU/GPU 批大小、GPU 树搜索和并行粒子计算。LightZero 社区也讨论过 GPU 加速树搜索的适用环节。 [自适应并行](https://arxiv.org/abs/2310.05313) · [MCTS-NC](https://doi.org/10.1016/j.softx.2025.102139) · [Particle MCTS](https://arxiv.org/abs/2605.08982) · [LightZero #285](https://github.com/opendilab/LightZero/issues/285)

## 启用搜索选项

两种批处理适用于单任务、离散动作、单观测 token 和绝对位置编码的 history TD5 配方。同树并发选叶目前支持单玩家环境。两项宽度默认均为 1，使用串行 C++ 搜索和 KV 缓存。每次只将一项宽度设为大于 1。重新编译 Cython 扩展后，从仓库根目录运行训练命令。

```bash
python setup.py build_ext --inplace
python -m zoo.atari.config.atari_unizero_config --env ALE/Pong-v5 --seed 0 --mcts-sibling-batch-size 3
python -m zoo.atari.config.atari_unizero_config --env ALE/Pong-v5 --seed 0 --mcts-leaf-batch-size 4
```

## Pong 搜索实测

用历史串行组在 281,341 步的 history TD5 权重，在同一张卡上重放相同的 ALE 轨迹。每档预算使用 6 个环境种子（733001–733006），热身 4 批后计时 64 批，共 384 个决策。各模式交错测两次，表中取树搜索耗时中位数，覆盖选边、推理、传输和回传。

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

相对串行，预取宽度 3 在两档预算均有 384/384 个首选动作、382/384 个根访问分布一致。并发宽度 4 的首选动作分别有 333/384 和 362/384 个一致。采集还会加入根噪声，并按时钟初始化平局选择的随机数。

固定同一权重，在独立种子 912031–912036 上自由对局，串行、预取宽度 3 和并发宽度 4 的六局均分为 **19.00、19.00、18.17**，均未触及上限。分别配对计时，预取和并发宽度 4 的每决策搜索提速为 3.70× 和 4.64×。预取与串行六局结果逐局相同，有四局的全部动作哈希一致。

## 三组从零训练和留出复评

截至 2026-12-07 核对，三组均已完成 seed 0 的训练。这里的串行组为三组对照中从零重跑的实验。每 20k 环境决策评估六局原分，评估关闭按命终止，单局上限为 12,000 决策。六局均分达到 19 或训练达到 400k 决策时结束。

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

在 80k、100k、120k 三个共同评估点，串行、预取和并发的窗口均分分别为 5.44、10.44、10.00。预取组在 200k、220k、240k 三个评估点的均分为 9.50。串行全程最高为 18.33。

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

将 `RUN_DIR` 和 `CHECKPOINT` 设为训练输出目录和断点路径，并在同一张 GPU 上运行以下命令。串行先记录实际应用到 ALE 的动作，各模式再按同一轨迹搜索。每次运行前 4 批用于热身，后 64 批计入 `tree_seconds`，覆盖选边、推理、传输和回传。表中的每种设置交错运行两次，取两次 `tree_seconds` 的中位数。[基准脚本](https://github.com/opendilab/LightZero/blob/v0.3.0/zoo/atari/benchmarks/unizero_search.py)

```bash
(
    set -e
    search_args=(--config "$RUN_DIR/total_config.py" --checkpoint "$CHECKPOINT"
                 --device cuda --seed 733001 --max-batches 68 --warmup 4)
    for visits in 25 50; do
        trace="pong-serial-$visits.json"
        python -m zoo.atari.benchmarks.unizero_search "${search_args[@]}" \
            --simulations "$visits" --record-actions --output "$trace"

        for mode in 'siblings3 --width 3' 'leaves2 --leaf-width 2' \
                    'leaves3 --leaf-width 3' 'leaves4 --leaf-width 4'; do
            read -r name option width <<< "$mode"
            python -m zoo.atari.benchmarks.unizero_search "${search_args[@]}" \
                --simulations "$visits" "$option" "$width" \
                --replay-actions "$trace" --output "pong-$name-$visits.json"
        done
    done
)
```

以下留出评估让策略自行选择动作，按局输出原分、决策数与时间截断标志。比较其他模式时使用同一断点和种子，指定对应的 `--width` 或 `--leaf-width`。

```bash
python -m zoo.atari.benchmarks.unizero_search \
    --config "$RUN_DIR/total_config.py" --checkpoint "$CHECKPOINT" \
    --seed 284031 --simulations 50 --leaf-width 4 --output pong-leaves4-heldout.json
```
