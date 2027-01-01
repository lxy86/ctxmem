[English](README.md) | [中文](README.zh-CN.md)

# ctxmem

**本地大模型的固定大小长上下文记忆。** 把长上下文压进一个大小不随
上下文长度增长的状态，之后随时查询——消费级显卡为主，CPU 可兜底。

> 状态：MVP / 研究预览。以下所有数字均由自带基准实测
> （`bench/run_bench.py`，原始 JSON 在 `results/`），没有外推。

## 原理

1. **在线 LoRA 状态（测试时训练）**：冻结基座模型，只对一个小 LoRA
   适配器（默认 rank 8，挂 `q_proj`/`v_proj`）在摄入时每 512 token
   做一步梯度更新，带逐矩阵范数钳制防止漂移。INT8 存储。
2. **显著性 token 保留（v2）**：显著性由冻结基座模型打分（不用演化中的
   LoRA，那会实测劣化保留选择）。显著 token 经 NMS 选点，连同 ±16 token
   上下文逐字保留；近重复 span 用 token shingle 包含度抑制；span 按密度
   评分、含数字 span 加权；总量固定上限（默认 2048 token），查询时重新
   prefill。事实、代码、编号靠它。
3. **显式溢出信号**：显著内容超过预算时统计淘汰量，超阈值后状态
   报告 `overflowed=True`，调用方应回退到完整上下文检索，而不是
   默默相信一个有损记忆。

这是有损压缩，不是无损 KV-cache 替代品；下面的基准专门测它在哪崩。

## 安装

```bash
pip install "git+https://github.com/lxy86/ctxmem.git"   # 尚未上 PyPI
ctxmem demo            # 一键 CPU demo（Qwen2.5-0.5B，needle 埋填充文本）
ctxmem demo --tiny     # 免下载冒烟测试（随机权重）
python -m ctxmem --version
```

## 快速开始

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from ctxmem import CtxMem, CtxMemConfig

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.bfloat16)

with CtxMem(model, tok, CtxMemConfig(retained_budget=2048)) as cm:
    cm.ingest_text(long_document)          # 分块测试时训练摄入
    print(cm.state_info())                 # 恒定大小、保留量、溢出信号
    if cm.overflow.overflowed:
        ...                                # 回退到完整上下文检索
    print(cm.generate("Question: ... Answer:"))
    cm.save("memory.ctxmem")               # 原子写入，文件大小恒定

cm2 = CtxMem.from_state(model, tok, "memory.ctxmem")   # 之后恢复
```

`ctxmem inspect memory.ctxmem` 不加载模型即可解析状态文件头（LoRA
布局、保留量/预算、溢出计数）。`cm.reset()` 清空记忆并复用实例。
可直接运行的完整版见 `examples/quickstart.py`，版本变更见
`CHANGELOG.md`。

## 硬件

| 档位 | 能跑什么 | 说明 |
|---|---|---|
| 消费级 GPU（推荐） | 7B 4-bit 已在 16 GB（T4）实测；更大模型未测 | 上下文状态恒定大小，显存主要被权重占 |
| CPU（兜底） | 小模型（0.5B–3B） | 同一代码路径，摄入较慢 |

## 实测结果

### GPU：Qwen2.5-7B-Instruct 4-bit，Colab Tesla T4 16 GB（fp16）

8 条 needle，保留预算 2048，`--retain-base`，合成填充。
原始 JSON：`results/bench-7b-gpu.json`。

| 上下文 token | 状态大小 | 保留 tok | needle 召回（ctxmem / 完整 KV） | 显存峰值 | 摄入 tok/s | 查询 s |
|---|---|---|---|---|---|---|
| 4096 | 2.415 MiB | 1010 | 8/8 / 8/8 | 10.13 GiB | 46 | 6.25 |
| 8192 | 2.415 MiB | 1007 | 7/8 / 8/8 | 10.73 GiB | 46 | 6.29 |
| 16384 | 2.415 MiB | 1196 | 8/8 / 8/8 | 11.37 GiB | 46 | 7.25 |
| 32768 | 2.415 MiB | 1176 | 7/8 / 8/8 | 11.66 GiB | 49 | 6.74 |

T4 是旧数据中心卡，16 GB 显存量级相当于 RTX 4060 Ti 16 GB 一档消费级卡，
但 fp16 算力弱于现代消费级卡，速度数字偏保守。L4 24 GB 未抢到（Colab 容量
HTTP 503），不声称 L4/14B/32B 数字。显存峰值含 4-bit 权重与完整 KV 基线缓存。
各档仅 LoRA 召回均为 0/8：逐字召回靠保留 token。

### 真实长文档：CPython 3.12 标准库源码拼接

Qwen2.5-0.5B-Instruct bf16，CPU VM（4 线程），8 条 needle，预算 2048。
语料由 `bench/make_real_corpus.py` 生成（PSF License 2.0）；
原始 JSON：`results/bench-realdoc-0.5B-cpu.json`。

| 上下文 token | 状态大小 | 保留 tok | needle 召回（ctxmem / 完整 KV） | 溢出信号 | 淘汰比 | 摄入 tok/s |
|---|---|---|---|---|---|---|
| 4096 | 0.525 MiB | 2039 | 8/8 / 8/8 | False | 0.348 | 37 |
| 8192 | 0.525 MiB | 2028 | 8/8 / 8/8 | True | 0.663 | 36 |
| 16384 | 0.525 MiB | 2042 | 8/8 / 8/8 | True | 0.835 | 31 |
| 32768 | 0.525 MiB | 2038 | 8/8 / 8/8 | True | 0.916 | 29 |

召回在真实文本上没塌，但近重复去重收益消失了：保留量顶满 2048 预算
（合成填充 16k 只用 966），溢出信号正确触发。needle 是插入代码中的英文
事实句，显著性+含数字加权使它被优先保留——这证明的是显著事实优先，
不是密集文档里什么都记得住。溢出触发时应回退完整上下文检索。

### CPU 合成填充（对照）

Qwen2.5-0.5B-Instruct bf16，CPU VM（4 线程），8 条 needle，预算 2048。

| 上下文 token | 状态大小 | 保留 tok | needle 召回（ctxmem / 完整 KV） | 溢出信号 | 摄入 tok/s |
|---|---|---|---|---|---|
| 4096 | 0.525 MiB | 800 | 8/8 / 8/8 | False | 34 |
| 8192 | 0.525 MiB | 933 | 8/8 / 8/8 | False | 31 |
| 16384 | 0.525 MiB | 966 | 7/8 / 8/8 | False | 34 |
| 32768 | 0.525 MiB | 985 | 7/8 / 8/8 | False | 36 |

v1 保留策略在 8k/16k 只有 4/8，上表为 v2 修复后（消融见
`results/ablation-retention-0.5B-cpu.json`）。Colab 分配尝试记录在
`results/gpu-attempts-2026-12-26.json` 与 `results/gpu-attempts-2026-12-27.json`。


## 复现

```bash
pip install torch transformers   # CPU 或 CUDA 版
python bench/run_bench.py --model Qwen/Qwen2.5-0.5B-Instruct --retain-base
python bench/make_real_corpus.py --out /tmp/ctxmem_corpus.txt
python bench/run_bench.py --model Qwen/Qwen2.5-0.5B-Instruct --retain-base \
    --corpus-file /tmp/ctxmem_corpus.txt
python -m pytest tests/ -q
```

## 限制

- 逐字召回受保留 token 预算限制；超容量的密集事实会被淘汰，
  并通过溢出信号报告。
- LoRA 状态记的是大意/风格，不是精确字符串。
- 摄入每 chunk 一次反向传播加一次基座打分前向，比纯 prefill 慢
  （CPU 0.5B 29-37 tok/s；T4 7B 4-bit 46-49 tok/s）。每次查询重 prefill
  保留前缀（T4 上 6.3-7.3 s）。
- 保留前缀伤害无关文本 PPL（12.3-14.6 vs 零上下文 6.525）；仅 LoRA 的
  PPL 6.49-6.53。查事实用保留前缀，通用续写关掉它（`use_retained=False`）。
- 状态文件里 LoRA 是 INT8 量化存储，重新加载的权重与保存前接近但
  不是逐比特相同。状态文件绑定基座模型的 LoRA 布局（rank/目标层/
  层数），布局不匹配时 `load` 以 `ValueError` 拒绝。

## 许可证

MIT。
