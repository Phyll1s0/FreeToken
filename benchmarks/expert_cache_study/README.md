# FreeToken 的两项专家缓存实验

两项改动分开验证。结果适用于单请求、单张 RTX A6000、Qwen3-30B-A3B BF16 和表内给定的专家缓存容量。

| 问题 | 对照 | 改动 | 观测结果 |
|---|---|---|---|
| [显存装不下一个解码步时，应该先回收哪些槽？](freetoken-decode-study/README.md) | 主线 `c6c6d25c`，376 槽，3.30 GiB | 6 行，优先回收靠后几层刚用的槽 | 公开基准每次请求耗时减少 23.57%，多轮四请求合计墙钟减少 14.81% |
| [按需预填充结束后，哪些专家该留下？](freetoken-prefill-study/README.md) | [PR #676](https://github.com/FlashML-org/FreeToken/pull/676) `9e387af7`，阈值 142，3,072 槽，27 GiB | 13 行，按当前块路由频率调整时间戳 | 多轮四请求合计服务端耗时减少 2.01% |

![小专家缓存下的整机服务测量](freetoken-decode-study/service.png)

## 如何理解数字

1. **先查实际槽数。** 在本模型中，48 层每步各选 8 个专家。376 槽比一整步少 8 槽。如果能多给 72 MiB，先测 384 槽的主线。小缓存实验在 384 槽及以上保持原有规则。
2. **分清两个阶段。** 主线上的实验只改解码。#676 在短预填充时按路由搬运专家，13 行实验进一步改变哪些权重容易被挤出。两项没有一起跑，百分比也不能相加。
3. **分清硬件和测量对象。** 表内结果来自完整模型服务。另有 RTX 4060 Laptop 的真实缓存查询和复制计时，使用路由回放与同等大小的随机数据，不能推算该机器整模型的响应时间。
4. **限制外推。** 这是一个小缓存下的机制验证。未测试生产流量、多模型并发和其他量化类型。补丁供独立实验副本使用。

## 复算

下面的命令在本目录运行，不依赖 CUDA。若本地已有 Python 3.10 以上版本和 NumPy，也可直接使用 `python` 执行两个 `verify.py`。每个子目录的说明给出了精确的源码提交和服务配置。`SHA256SUMS` 供校验文件完整性。

```bash
python3 freetoken-decode-study/demo.py
uv run --python 3.12 --with numpy python freetoken-decode-study/verify.py
uv run --python 3.12 --with numpy python freetoken-prefill-study/verify.py
```

匿名记录只用于复算结果。公开的 GSM8K 基准可以重新运行，私有多轮请求、路由记录、模型权重和登录配置没有打包。
