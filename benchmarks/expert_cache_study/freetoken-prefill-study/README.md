# FreeToken 短预填充结束时应先淘汰谁？

在 RTX A6000 上，用当前输入块的专家路由次数调整 LRU 顺序，四次请求的平均总耗时从 **7.405 秒降至 7.256 秒**。相对同阈值的 [FreeToken PR #676](https://github.com/FlashML-org/FreeToken/pull/676) 原方法，节省 **2.01%**，配对 bootstrap 95% 区间为 1.12% 至 3.08%。这是单模型、单卡、单并发、短输出的实验。本项未直接比较当前主线和 #676 的预填充速度。

## 改了哪一步

1. [main 快照 c6c6d25](https://github.com/FlashML-org/FreeToken/blob/c6c6d25cafcfb707651eeaf9fe5d19f269a79496/python/freetoken/layers/moe.py#L405-L445) 在本次 Qwen 使用的通用 MoE offload 预填充路径上准备整层专家，可用双缓冲把传输和计算重叠。开启命中复制后，稳定槽里的权重可从显存汇集。
2. [PR #676 快照 9e387af](https://github.com/FlashML-org/FreeToken/blob/9e387af76e172919d4e45151490efc48e967c397/python/freetoken/moe/offload_cache.py#L1119-L1144) 新增短块路径。当本次实际处理的 token 数在 1 至 N 之间时，按路由去重，命中直接用槽，缺失才搬。更长的块仍准备整层。默认 N 为 0。
3. [13 行实验补丁](pr676-age.patch) 使用去重前的 top-8 结果。每层统计 128 个频次，按该层最大次数缩放到 1 至 128 档。在最后一层完成缓存准入后，给本块用过且仍在显存的专家写入更细的时间戳。高频专家较晚被淘汰。随后将逻辑时钟前移 128，保证新一轮解码的访问比这些时间戳更新。

### 为什么 #676 涉及 22 个文件

从共同祖先到该 PR 的快照，共 12 个提交、增加 536 行、删除 52 行。[入口](https://github.com/FlashML-org/FreeToken/blob/9e387af76e172919d4e45151490efc48e967c397/python/freetoken/layers/moe.py#L352-L372)按本次实际计算的 token 数选择路径。启用时要求使用 GPU 解码。按需分支将同层所有路由去重，每批最多查询 128 个专家，先复制这一批缺失的权重，再查下一批。矩阵乘接收的是槽号，所以需要区分两种数量。假如一层有 128 个专家，缓存有 3,072 个槽，访问权重要用物理槽号，选择合适的计算分块仍要参考原来的一层 128 个专家。PR 因而还改了槽位对齐、若干量化后端、配置、文档与测试。

主线的 GPU 解码已经可以按需读专家。主线的 [DeepSeek V4 专用路径](https://github.com/FlashML-org/FreeToken/blob/c6c6d25cafcfb707651eeaf9fe5d19f269a79496/python/freetoken/models/deepseek_v4/moe.py#L120-L146) 也会在可用的锁页层上、当块长乘 top-k 小于专家总数和最小池容量时按需加载。#676 将可调的短块路径引入本次 Qwen 使用的通用预填充实现。两者的判定条件不同。

### 用两个新 token 算一次

以当前输入块只有两个新 token 为例，每个 token 选 8 个专家。如果两个集合有 4 个专家重合，就只需 12 个不同专家。假设其中 5 个已经命中，#676 在这一层只需从主存搬 7 行，一共 63 MiB。主线要在暂存区准备 128 行，共 1,152 MiB，其中命中的行可由显存内复制提供。两者最终计算的路由相同。整层方案能提前准备下一层，按需方案要等路由结果，长块可能损失传输与计算的重叠。这个算例只说明字节量，未把它换算成时间。

例如，同层两个仍在缓存的专家分别被选中 1 次和 30 次，层内最大值为 30。原方法把它们放进同一次 LRU 查询，命中和新装入的专家使用相同的时间戳。补丁用 `1 + floor(127 × 次数 / 层内最大次数)` 得到 5 和 128。下次需要腾位置时，前者更容易被淘汰。已经被挤出显存的专家不会被重新装入。

本次按需块的路由、当块准入和专家乘法不变。后续请求的命中可以变化。计数表占 48 × 128 × 4 = 24 KiB，另有临时张量和计算开销。实验只验证了顺序执行、单一专家池、每层 128 个专家的 BF16 GPU 解码。补丁没有独立开关，在满足代码条件的按需路径上直接生效，不能直接用于生产。频率与最近访问联合管理缓存已有公开讨论，见 [FreeToken #174](https://github.com/FlashML-org/FreeToken/issues/174)。

## 结果

| 同轮比较 | N | 四请求合计 ms | 首 token ms/请求 | 后续 ms/token | 解码缺失行/组 | 总耗时节省 |
|---|---:|---:|---:|---:|---:|---:|
| #676 原方法 | 142 | 7405.01 | 1501.57 | 26.90 | 2136.75 | 基线 |
| 高频优先 | 142 | 7256.48 | 1474.45 | 26.13 | 2035.58 | 2.01% |
| #676 原方法 | 8192 | 7831.03 | 1586.06 | 28.59 | 2355.58 | 基线 |
| 高频优先 | 8192 | 7362.83 | 1502.34 | 26.03 | 2017.08 | 5.98% |

142 是早先在开发集调出的阈值，48 个请求中有 21 个进入按需路径。8192 让这批请求全部按需，原方法变慢。两个阈值下各自的相对节省不能直接横比，绝对耗时更低的是 142 加高频优先。N=142 时，首个全冷请求的总耗时节省 0.64%，其余三个请求合计节省 2.69%。

第二次只固定 N=142，换四种时间戳规则。原方法耗时 7384.23 ms。全部统一刷新节省 0.21%（区间 −0.06% 至 0.55%），低频优先节省 0.37%（−0.40% 至 1.33%），高频优先节省 2.30%（1.37% 至 3.42%）。仅刷新时间戳并未稳定提速。两轮复用了同一批评估对话，不能合并成 24 个独立组。

## 复核数据

需要 Python 3 和 NumPy。可在没有 GPU 的机器上运行。

```bash
python verify.py
# 或使用 uv
uv run --with numpy python verify.py
```

[记录表](a6000.csv) 只包含分组编号、执行位置、时间和计数。288 行 = 两轮 × 每轮保留 4 种配置 × 12 组 × 3 次计时。第一轮实际交错了 6 种配置，两个涉及额外策略的配置未收录，故位置编号可到 6。第二轮 4 种配置全部收录。预热、无效的早期对照、原始对话、输出 token、机器地址及运行时控制接口均未收录。脚本能复核汇总和区间，不能用这份表重建原始对话或再次验证模型输出。

- **设置**　RTX A6000 48 GiB，单 GPU，Xeon Gold 6330，驱动 570.195.03，PyTorch 2.14.1，Triton 3.8.0，flashlib 0.4.0。[Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) BF16，48 层，每层 128 个专家，一行 9 MiB。服务实际使用 3072 槽，合计 27 GiB，KV 16384 页，每页 1 token。27 GiB 仅为专家缓存。
- **回放**　24 段 ShareGPT 真实对话组成 12 组。每组从空 KV 和专家缓存开始，串行执行 A1、B1、A2、B2，组内保留状态。追问取归档上下文，生成长度依次为 16、16、12、12，温度 0。每组四个首 token 和 52 个后续 token。
- **公平性**　单一原生服务进程，空闲时切换配置。每组每种方法先一次预热核验，再计时三次，各配置在每个执行位置出现次数均衡。归档核对了初始状态、逐 token 输出、输入长度和前缀长度，并在相同配置下核对终态与缺失数。计时代码通过实验接口切换原方法和候选，函数体与 PR 快照及补丁分别对齐。没有把不同 Git 分支的整个二进制替换来做对比。
- **统计**　按四请求合计耗时取三次中位的那一次，分项取同一次。服务端首 token 用排队加 prompt 处理时间估算，后续耗时为该组 decode 时间除以 52。节省为 1 − 候选合计 / 基线合计。按组配对重采样 6000 次，NumPy 随机种子 676，取 2.5% 和 97.5% 分位数。总耗时为服务端口径，客户端墙钟另计。

## 在独立的 FreeToken 实验副本上检查补丁

补丁基于 PR 快照。下列命令在本目录执行，需要 Git 和可访问的远端。已有包含该提交的仓库时，只需运行 `python verify.py --repo /path/to/FreeToken`，它在临时目录验证应用、语法和反向还原，不写入现有仓库。

```bash
git clone --no-checkout https://github.com/FlashML-org/FreeToken.git ../FreeToken-676-lab
git -C ../FreeToken-676-lab fetch origin refs/pull/676/head
git -C ../FreeToken-676-lab switch --detach 9e387af76e172919d4e45151490efc48e967c397
python verify.py --repo ../FreeToken-676-lab
# 第一次基线测量完成、服务停止后，在该实验副本中应用
git -C ../FreeToken-676-lab apply "$PWD/pr676-age.patch"
```

用独立服务做新实验可参考以下参数。两次启动应使用相同参数、相同输入和相同冷缓存起点，先确认实际槽数，完成预热再计时。原实验在已有服务内把槽数从上一阶段切回 3072，切换过程不计时。以下为等价目标配置，独立进程测试与原单进程交错协议有差别。

```bash
ft serve --gpu 0 --host 127.0.0.1 --port 19530 --model "$MODEL" --served-model-name qwen \
  --attention-backend triton --moe-strategy offload --moe-cache-size 3072 \
  --moe-prefill-hit-d2d --moe-prefill-demand-tokens 142 --num-tokens 16384 \
  --max-seq-len-override 4096 --max-prefill-length 4096 --max-running-requests 1 \
  --cuda-graph-max-bs 1 --moe-collect-stats --decode-log-interval 10000000 \
  --enable-timings-report --enable-cache-report
```

该快照与核对过的主线在共同祖先之后分别有 12 和 48 个独有提交，不能把关闭开关当成切换到了主线。准备上游贡献前，仍需按 [FreeToken 贡献要求](https://github.com/FlashML-org/FreeToken/blob/c6c6d25cafcfb707651eeaf9fe5d19f269a79496/CONTRIBUTING.md) 基于适用的主线版本补做端到端对照。补丁上下文来自 Apache-2.0 许可的 [FreeToken 源码](https://github.com/FlashML-org/FreeToken/tree/9e387af76e172919d4e45151490efc48e967c397)，附[上游许可](LICENSE.FreeToken)。
