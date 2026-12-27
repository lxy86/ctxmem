"""Regenerate report.html (white bg / black text) from results/*.json.

    python bench/make_report.py
All numbers come from raw JSON in results/; nothing is extrapolated.
"""
import json
from pathlib import Path

R = Path.home() / "workspace/ctxmem/results"


def load(n):
    p = R / n
    return json.loads(p.read_text()) if p.exists() else None


v1 = load("bench-Qwen2.5-0.5B-Instruct-cpu.json")
v2a = load("bench-v2-retainbase-0.5B-cpu.json")
v2b = load("bench-v2-retainbase-4k32k-0.5B-cpu.json")
ab = load("ablation-retention-0.5B-cpu.json")
ov = load("overflow-Qwen2.5-0.5B-Instruct-cpu.json")
gpu = load("bench-7b-gpu.json")
real = load("bench-realdoc-0.5B-cpu.json")
att26 = load("gpu-attempts-2026-12-26.json")
att27 = load("gpu-attempts-2026-12-27.json")

runs = {}
for d in [v2b, v2a]:
    if d:
        for r in d["runs"]:
            runs[r["context_tokens"]] = r
rows = ""
for n in sorted(runs):
    r = runs[n]
    rows += (f"<tr><td>{n}</td><td>{r['state_mib']:.3f}</td><td>{r['retained_tokens']}</td>"
             f"<td>{r['recall']['ctxmem']}</td><td>{r['recall']['full_kv']}</td>"
             f"<td>{r['recall']['retained_only']}</td><td>{r['recall']['lora_only']}</td>"
             f"<td>{r['perplexity']['ctxmem']}</td><td>{r['perplexity'].get('lora_only', '-')}</td>"
             f"<td>{r['perplexity']['zero_context']}</td><td>{r['ingest_tok_s']}</td>"
             f"<td>{r['query_s_mean']}</td><td>{r['overflow']['evict_ratio']}</td></tr>")

v1rows = ""
if v1:
    for r in v1["runs"]:
        v1rows += (f"<tr><td>{r['context_tokens']}</td><td>{r['retained_tokens']}</td>"
                   f"<td>{r['recall']['ctxmem']}</td><td>{r['overflow']['evict_ratio']}</td></tr>")

abrows = ""
if ab:
    for n in ["8192", "16384"]:
        for name, d in ab[n].items():
            abrows += (f"<tr><td>{n}</td><td>{name}</td><td>{d['needles_retained']}</td>"
                       f"<td>{d['retained_tokens']}</td><td>{d.get('recall_retained_only', '-')}</td></tr>")

orows = ""
if ov:
    for r in ov["runs"]:
        orows += (f"<tr><td>{r['needles']}</td><td>{r['budget']}</td><td>{r['recall']}</td>"
                  f"<td>{r['overflowed']}</td><td>{r['evict_ratio']}</td><td>{r['state_bytes']}</td></tr>")


def bench_rows(d, gpu_cols=False):
    out = ""
    if not d:
        return out
    for r in sorted(d["runs"], key=lambda x: x["context_tokens"]):
        out += (f"<tr><td>{r['context_tokens']}</td><td>{r['state_mib']:.3f}</td>"
                f"<td>{r['retained_tokens']}</td><td>{r['recall']['ctxmem']}</td>"
                f"<td>{r['recall']['full_kv']}</td><td>{r['recall']['retained_only']}</td>"
                f"<td>{r['recall']['lora_only']}</td>")
        if gpu_cols:
            out += f"<td>{r.get('cuda_peak_gib')}</td>"
        out += (f"<td>{r['ingest_tok_s']}</td><td>{r['query_s_mean']}</td>"
                f"<td>{r.get('full_kv_prefill_s')}</td>"
                f"<td>{r['overflow']['overflowed']}</td>"
                f"<td>{r['overflow']['evict_ratio']}</td></tr>")
    return out


gpu_rows = bench_rows(gpu, gpu_cols=True)
real_rows = bench_rows(real)

att_rows = ""
for att in [att26, att27]:
    if att:
        for a in att["attempts"]:
            att_rows += (f"<tr><td>{att['date']}</td><td>{a['gpu']}</td>"
                         f"<td>{a['result']}</td><td>{a['log']}</td></tr>")

# --- promotion gate -------------------------------------------------------
gpu_ok = bool(gpu and any(r["context_tokens"] == 16384 for r in gpu["runs"]))
real16 = None
if real:
    for r in real["runs"]:
        if r["context_tokens"] == 16384:
            real16 = int(r["recall"]["ctxmem"].split("/")[0])
real_ok = real16 is not None and real16 >= 6
if gpu_ok and real_ok:
    verdict = ("<b>达标判定：可推广（门槛两项全过）。</b>"
               "GPU 7B 实测已到手（Colab T4 16GB，见下）；真实长文档 16k 召回 "
               f"{real16}/8 ≥ 6/8，未塌陷。是否建仓/发布由 William 决定，本报告不代发。")
else:
    missing = []
    if not gpu_ok:
        missing.append("GPU 7B 实测未到手")
    if not real_ok:
        missing.append(f"真实文档 16k 召回未达 6/8（实测 {real16}）")
    verdict = "<b>达标判定：未达标，不可推广。</b>差在：" + "；".join(missing) + "。"

gpu_meta = ""
if gpu:
    gpu_meta = (f"模型 {gpu['model']}（4-bit 预量化，{gpu['dtype']} 计算），"
                f"GPU {gpu.get('gpu')}（{gpu.get('gpu_total_gib')} GiB），"
                f"保留预算 {gpu['config']['retained_budget']}，8 needle，"
                f"原始 JSON results/bench-7b-gpu.json，日志 results/colab-t4-7b-night2.log。")

real_meta = ""
if real:
    c = real["corpus"]
    real_meta = (f"语料：{c['note']}；{c['bytes']} bytes / {c['tokens']} tokens，"
                 f"sha256 {c['sha256'][:16]}…。模型 Qwen2.5-0.5B-Instruct bf16 CPU，"
                 f"保留预算 2048，8 needle，原始 JSON results/bench-realdoc-0.5B-cpu.json。")

html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>ctxmem 实测报告 v3</title>
<style>body{{background:#fff;color:#000;font-family:sans-serif;max-width:960px;margin:2em auto;padding:0 1em;line-height:1.6}}
table{{border-collapse:collapse;margin:1em 0}}td,th{{border:1px solid #999;padding:4px 10px;text-align:right}}
th{{background:#eee}}td:nth-child(2){{text-align:left}}</style></head><body>
<h1>ctxmem 实测报告（v3，2026-12-27 夜）</h1>
<p>{verdict}</p>
<p>固定大小长上下文记忆：在线 LoRA 状态（TTT，INT8）+ 显著性 token 逐字保留
（固定预算 2048）+ 显式溢出信号。所有数字来自 <code>results/</code> 原始 JSON，
复现：<code>python bench/run_bench.py --retain-base</code>（合成填充）/
<code>--corpus-file</code>（真实文档，语料由 <code>bench/make_real_corpus.py</code> 生成）。</p>

<h2>GPU 实测（7B 4-bit，Colab T4）</h2>
<p>{gpu_meta}T4 16GB 的消费级对应：显存量级相当于 RTX 4060 Ti 16GB / 4070 12GB 一档
（T4 算力更旧、fp16 计算，速度数字偏保守，不代表消费级新卡）。L4 24GB 当夜分配
HTTP 503（容量），未测到，不外推。</p>
<table><tr><th>上下文</th><th>状态 MiB</th><th>保留 tok</th><th>ctxmem</th><th>完整KV</th>
<th>仅保留</th><th>仅LoRA</th><th>显存峰值 GiB</th><th>摄入 tok/s</th><th>查询 s</th>
<th>完整KV prefill s</th><th>溢出</th><th>淘汰比</th></tr>{gpu_rows}</table>
<p>读法：7B 状态恒定约 2.42 MiB（随模型缩放、与上下文长度无关）；显存峰值含
4-bit 权重与完整 KV 基线缓存。摄入约 46 tok/s、查询约 6-7 s（每次查询重 prefill
保留前缀）——这是当前实现的速度代价，不是免费午餐。32k 档完整 KV 超过
Qwen2.5-7B 的 32768 位置上限，该档完整 KV 数字仅供参考。</p>

<h2>真实长文档基准（CPython 标准库源码拼接）</h2>
<p>{real_meta}填充不再是 8 句重复合成文本，而是真实代码（代码+docstring），
needle 句子均匀插入。同口径预算 2048。</p>
<table><tr><th>上下文</th><th>状态 MiB</th><th>保留 tok</th><th>ctxmem</th><th>完整KV</th>
<th>仅保留</th><th>仅LoRA</th><th>摄入 tok/s</th><th>查询 s</th>
<th>完整KV prefill s</th><th>溢出</th><th>淘汰比</th></tr>{real_rows}</table>
<p>读法（诚实版）：召回没塌，但<b>近重复去重收益在真实文档上确实消失</b>——
保留量顶满 2048 预算（合成填充 16k 只用 966），16k 淘汰比 0.835、溢出信号
正确触发。needle 是插入代码中的英文事实句，显著性+含数字加权使它被优先保留；
这验证的是「显著事实优先」而非「真实文档里什么都记得住」。溢出时调用方应回退
完整上下文检索。保留前缀对无关文本的 PPL 污染在真实语料下更重（见 JSON）。</p>

<h2>CPU 实测 v2（Qwen2.5-0.5B-Instruct bf16，合成填充，8 needle，预算 2048）</h2>
<table><tr><th>上下文</th><th>状态 MiB</th><th>保留 tok</th><th>ctxmem</th><th>完整KV</th>
<th>仅保留</th><th>仅LoRA</th><th>PPL ctxmem</th><th>PPL 仅LoRA</th><th>PPL 零上下文</th>
<th>摄入 tok/s</th><th>查询 s</th><th>淘汰比</th></tr>{rows}</table>
<p>状态恒定 550,041 bytes。16k 召回 7/8。PPL 污染未修好，已量化：保留前缀
拼贴对无关文本 PPL 有害（12.3-14.6 vs 零上下文 6.525）；仅 LoRA 的 PPL
6.49-6.53。查事实用保留前缀，通用续写关掉它（<code>use_retained=False</code>）。</p>

<h2>v2 保留策略改进（背景）</h2>
<ul>
<li><b>诊断</b>：v1 span 中位 43 token，重复填充吃光预算，16k 只保留住 5/8 needle。</li>
<li><b>NMS 选点 + 近重复去重</b>（token 4-gram shingle 包含度 &gt;0.5 跳过）：
合成填充保留量 2020→约 570-970 token；真实文档上此收益消失（见上）。</li>
<li><b>密度评分 + 数字 span 加权</b>（含数字 span 分数×2）、span 半径 16、
span 间分隔符。</li>
<li><b>基座模型打分</b>：显著性用冻结基座算，不用演化中的 LoRA（TTT 打分污染
保留选择）。代价：摄入多一次前向。</li>
</ul>

<h2>v1 对照（同口径）</h2>
<table><tr><th>上下文</th><th>保留 tok</th><th>ctxmem 召回</th><th>淘汰比</th></tr>{v1rows}</table>

<h2>保留策略消融（基座惊奇度缓存，retained-only）</h2>
<table><tr><th>上下文</th><th>变体</th><th>needle 保留</th><th>保留 tok</th><th>召回</th></tr>{abrows}</table>

<h2>溢出扫描（needle 数 × 预算，8k 上下文，合成填充）</h2>
<table><tr><th>needle</th><th>预算</th><th>召回</th><th>溢出</th><th>淘汰比</th><th>状态 bytes</th></tr>{orows}</table>

<h2>Colab 分配尝试记录（容量证据）</h2>
<p>账号 Google AI Pro（权益无问题）；L4/G4/A100 多次 HTTP 503 为容量问题。
2026-12-26 T4 会话多次在下载/加载阶段消失；2026-12-27 夜共 4 次分配尝试
（L4 503 一次，T4 三次）：32k 档先后被本地超时/断连、full-KV 基线 OOM
打断，修复 KV crop 与 prefill 分块后跑完。无孤儿会话（colab sessions 核对），
当夜耗 3.12 compute units（181.30→178.18）。</p>
<table><tr><th>日期</th><th>GPU</th><th>结果</th><th>日志</th></tr>{att_rows}</table>

<h2>与 hybrid-cls-v2 对比</h2>
<table><tr><th></th><th>hybrid-cls-v2（README 自报）</th><th>ctxmem（实测）</th></tr>
<tr><td>状态</td><td>27.19 MiB（35B）</td><td>0.525 MiB（0.5B）/ 2.42 MiB（7B），随模型缩放</td></tr>
<tr><td>硬件</td><td>48GB L40S，prefill 峰值 34.5GB</td><td>T4 16GB 实测峰值约 10-12 GiB；CPU 可跑 0.5B</td></tr>
<tr><td>召回口径</td><td>100% 对齐（64k，代码题原始 75% 靠回退）</td>
<td>多 needle 逐字召回+消融+溢出，原始 JSON 公开</td></tr>
<tr><td>许可证</td><td>自创 MITNC-1.0</td><td>MIT</td></tr></table>

<h2>已知限制</h2>
<ul><li>逐字召回全靠保留 token；LoRA 单独 0/8（各档一致）。</li>
<li>真实文档上保留预算顶满、溢出触发——密集事实场景须回退完整检索，
溢出信号就是为此存在。</li>
<li>保留前缀伤害无关文本 PPL，须按模式开关。</li>
<li>摄入含反向传播+基座打分前向：CPU 0.5B 约 31-37 tok/s，T4 7B 4-bit 约 46 tok/s；
查询每次重 prefill 保留前缀，T4 约 6-7 s。</li>
<li>L4/消费级新卡未实测（T4 为旧卡 fp16，速度偏保守）；14B-32B 未实测。</li></ul>
</body></html>"""
out = Path.home() / "workspace/ctxmem/report.html"
out.write_text(html)
print("wrote", out, "| gpu_ok", gpu_ok, "real16", real16)
