# -*- coding: utf-8 -*-
"""生成自包含的单页 HTML 报告（图片内嵌 base64，可直接发微信/手机看）。"""
import base64
import json
from pathlib import Path

import pandas as pd

import config as C

M = json.loads((C.REP_DIR / "metrics.json").read_text(encoding="utf-8"))
SC = pd.read_csv(C.REP_DIR / "strategy_compare.csv")
KS = pd.read_csv(C.REP_DIR / "ks_table.csv")
IV = pd.read_csv(C.REP_DIR / "iv_table.csv")
RULE = pd.read_csv(C.REP_DIR / "rules.csv")


def img(name):
    b = (C.FIG_DIR / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode()


perf = M["模型表现"]
rule = M["规则层"]
th = M["阈值策略"]


def pct(x, d=2):
    return f"{x*100:.{d}f}%"


strategy_rows = ""
for _, r in SC.iterrows():
    strategy_rows += f"""<tr><td>{r['策略']}</td><td class="n">{int(r['笔数']):,}</td>
      <td class="n">{pct(r['坏账率'])}</td><td class="n">{int(r['每笔净收益元']):,} 元</td>
      <td class="n">{pct(r['放款收益率'])}</td></tr>"""

perf_rows = ""
for p in perf:
    perf_rows += f"""<tr><td>{p['模型']}</td><td class="n">{p['训练集AUC']:.4f}</td><td class="n">{p['训练集KS']:.4f}</td>
      <td class="n"><b>{p['测试集AUC']:.4f}</b></td><td class="n"><b>{p['测试集KS']:.4f}</b></td></tr>"""

iv_rows = ""
for _, r in IV.head(10).iterrows():
    iv_rows += f"<tr><td>{r['var']}</td><td class='n'>{r['iv_contrib']:.4f}</td><td class='n'>{r['strength']}</td></tr>"

rule_rows = ""
for _, r in RULE.iterrows():
    rule_rows += f"<tr><td>{r['规则']}</td><td>{r['口径']}</td><td class='n'>{pct(r['命中率'])}</td><td class='n'>{pct(r['命中样本坏账率'])}</td></tr>"

ks_rows = ""
for _, r in KS.iterrows():
    ks_rows += f"<tr><td class='n'>{int(r['bucket'])+1}</td><td class='n'>{r['lo']:.0f}–{r['hi']:.0f}</td><td class='n'>{int(r['n']):,}</td><td class='n'>{pct(r['bad_rate'])}</td><td class='n'>{pct(r['cum_bad'])}</td></tr>"

html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>消费信贷准入策略与信用评分卡建模 · 王驰</title>
<style>
:root{{--navy:#1f3864;--red:#c00000;--grey:#6b7280;--line:#e5e7eb;--bg:#fbfbfd}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:#1f2328;
 font:15px/1.75 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:860px;margin:0 auto;padding:40px 28px 80px;background:#fff}}
h1{{font-size:27px;line-height:1.35;color:var(--navy);margin:0 0 6px;letter-spacing:-.3px}}
.sub{{color:var(--grey);font-size:13.5px;margin-bottom:26px}}
h2{{font-size:17px;color:var(--navy);margin:38px 0 12px;padding-bottom:7px;border-bottom:2px solid var(--navy)}}
h3{{font-size:14.5px;margin:22px 0 8px;color:#243b6b}}
p{{margin:9px 0}}
table{{width:100%;border-collapse:collapse;font-size:13.5px;margin:12px 0 6px}}
th{{background:#f3f5f9;color:#33415c;font-weight:600;text-align:left;padding:8px 10px;border-bottom:1px solid var(--line)}}
td{{padding:7px 10px;border-bottom:1px solid var(--line)}}
td.n{{text-align:right;font-variant-numeric:tabular-nums}}
tr.best td{{background:#f0f5ff;font-weight:600}}
img{{width:100%;border:1px solid var(--line);border-radius:6px;margin:10px 0}}
.kpi{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0 8px}}
.kpi div{{background:#f5f7fb;border-radius:8px;padding:14px 12px;text-align:center}}
.kpi b{{display:block;font-size:22px;color:var(--navy);font-variant-numeric:tabular-nums}}
.kpi span{{font-size:12px;color:var(--grey)}}
.note{{background:#fdf7e8;border-left:3px solid #bf9000;padding:11px 14px;font-size:13.5px;margin:14px 0;border-radius:0 6px 6px 0}}
.quote{{background:#f5f7fb;border-left:3px solid var(--navy);padding:12px 15px;font-size:13.5px;margin:14px 0;border-radius:0 6px 6px 0}}
code{{background:#f1f3f6;padding:1px 5px;border-radius:4px;font-size:12.5px}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
@media(max-width:680px){{.kpi{{grid-template-columns:repeat(2,1fr)}}.two{{grid-template-columns:1fr}}}}
@media print{{body{{background:#fff}}.wrap{{padding:0}}}}
</style></head><body><div class="wrap">

<h1>消费信贷准入策略与信用评分卡建模</h1>
<div class="sub">LendingClub 2007–2011 · 39,786 条已结清贷款 · 跨时间 OOT 验证 ｜ 王驰 ｜ 2026.12</div>

<p>一套从原始数据到<b>决策阈值</b>的完整风控链路：硬规则守底线 → 评分卡排序 → 阈值决定通过率 → 跨年 OOT 验证稳定性 → 用「通过率–坏账率–每笔收益」定最终分数线。</p>

<div class="kpi">
  <div><b>0.678</b><span>跨年测试集 AUC</span></div>
  <div><b>0.265</b><span>KS</span></div>
  <div><b>&lt;0.06</b><span>跨期 PSI</span></div>
  <div><b>+10.7%</b><span>每笔净收益提升</span></div>
</div>

<h2>一、三层策略的实际效果</h2>
<p>测试集为 <b>2011 下半年</b>（12,493 笔，完全未参与训练与调参）。经济性口径：利息收入 − 资金成本（5%/年）− 违约损失（LGD 75%）。</p>
<table>
<tr><th>策略</th><th class="n">放款笔数</th><th class="n">坏账率</th><th class="n">每笔净收益</th><th class="n">放款收益率</th></tr>
{strategy_rows}
</table>
<div class="note"><b>怎么读这张表：</b>加上评分卡后，放款量只减少 3%，坏账率再降 0.8pct，<b>每笔净收益提升 10.7%</b>。
但总收益从 1,732 万降到 1,398 万——因为少放了 27% 的单。这套策略适合<b>资金/授信额度受限</b>的场景；要冲规模，阈值就该往右移。这个取舍才是策略岗真正在做的事。</div>

<h2>二、模型表现：评分卡 vs LightGBM</h2>
<p>按时间切分（训练 2007–2010 / 验证 2011H1 / 测试 2011H2），LightGBM 用验证集早停。入模字段全部为<b>申请时点可知</b>的信息，已剔除 <code>grade</code>、<code>int_rate</code> 这类定价结果。</p>
<table>
<tr><th>模型</th><th class="n">训练 AUC</th><th class="n">训练 KS</th><th class="n">测试 AUC</th><th class="n">测试 KS</th></tr>
{perf_rows}
</table>
<p>评分卡<b>训练到测试几乎没有衰减</b>（0.6772 → 0.6778），这是它在强监管行业活到今天的原因；LightGBM 只多 0.007 AUC，代价是可解释性和持续的模型监控成本。</p>
<img src="{img('03_KS曲线.png')}" alt="KS 曲线">

<h2>三、特征体系：IV 筛选与"失效的强变量"</h2>
<p>手写卡方分箱（相邻箱卡方 p&lt;0.02 才停止合并，最小箱占比 5%），再用 WOE 编码入模。最终 10 个变量：</p>
<table>
<tr><th>变量</th><th class="n">IV</th><th class="n">强度</th></tr>
{iv_rows}
</table>
<img src="{img('01_特征IV排序.png')}" alt="IV 排序">
<div class="quote"><b>为什么 <code>delinq_2yrs</code> 这类"教科书强变量"是废的？</b> IV 只有 0.0007。
因为 LendingClub 自己已经用这条规则筛过一遍了——<b>在已放款客群上，被前置规则过滤掉的变量会失去区分度</b>。这是理解样本选择偏差最直观的例子，也是这个数据集真正难的地方。</div>

<h2>四、规则层：拦截率与代价</h2>
<p>5 条硬规则，阈值全部取自训练期单变量分档，没有碰测试集。</p>
<table>
<tr><th>规则</th><th>业务口径</th><th class="n">命中率</th><th class="n">命中组坏账率</th></tr>
{rule_rows}
</table>
<p>合并效果（测试集）：拒绝 <b>{pct(rule['规则拒绝率'])}</b> 的申请，拒绝组坏账率 <b>{pct(rule['拒绝组坏账率'])}</b>（全量的 {rule['拒绝组风险倍数']} 倍），
捕获 <b>{pct(rule['坏账捕获率'])}</b> 的坏样本，误杀 {pct(rule['好客户误杀率'])} 的好客户，剩余池坏账率降到 <b>{pct(rule['剩余池坏账率'])}</b>。</p>
<div class="note"><b>关键认知：规则的杀伤力有限。</b>拒绝掉四分之一客户，也只能把坏账率从 15.6% 压到 13.5%，代价是误杀近 23% 的好客户。规则只适合挡"一票否决"的红线，排序必须交给模型。</div>

<h2>五、排序能力与稳定性</h2>
<div class="two">
<div><img src="{img('04_评分分布.png')}" alt="评分分布"></div>
<div><img src="{img('06_跨年PSI.png')}" alt="PSI"></div>
</div>
<table>
<tr><th class="n">十分位</th><th class="n">分数区间</th><th class="n">样本</th><th class="n">坏账率</th><th class="n">累计坏样本</th></tr>
{ks_rows}
</table>
<p>最低分箱坏账率是最高的 <b>{KS.iloc[0]['bad_rate']/KS.iloc[-1]['bad_rate']:.1f} 倍</b>，全程单调。分数 PSI 在 2011H1 / H2 分别为
<b>{M['PSI']['2011H1']:.4f}</b> / <b>{M['PSI']['2011H2']:.4f}</b>，均在稳定区间（&lt;0.1）。</p>

<h2>六、阈值决策</h2>
<img src="{img('05_阈值权衡曲线.png')}" alt="阈值权衡">
<p>在规则通过池内扫 69 个 Cut-off，约束总通过率 ≥ 60%，取<b>每笔净收益最大</b>的分数线：<b>{th['选定cutoff']:.1f} 分</b>
（通过率 {pct(th['最终通过率'])}，坏账率 {pct(th['最终坏账率'])}，每笔净收益 {th['最终每笔净收益元']:,} 元）。</p>
<div class="quote"><b>为什么不用"总收益最大"？</b>因为在本样本里每笔贷款的期望收益都是正的，总收益随放款量单调上升，"总收益最优"永远等于"全放"。
真正的问题不是"放不放"，而是<b>在给定资金与风险偏好下，这一笔该不该放</b>。</div>

<h2>七、三个诚实的结论</h2>
<h3>1. AUC 0.68 不是模型差，是样本决定的</h3>
<p>这里只有"已放款"客户，缺少被拒绝的申请（reject inference 问题），客群同质性极高。在这个前提下，跨年 OOT 上 AUC 0.678 / KS 0.265 是<b>可上线的水平</b>。</p>
<h3>2. 把定价结果放回模型，指标只涨 0.02</h3>
<p>对照实验：把 <code>grade</code> / <code>int_rate</code> 加回模型，测试 AUC 0.6778 → 0.6966。用平台的定价结果预测违约等于<b>用答案预测答案</b>——而即便这么做，也只提升了 0.019，说明平台自身的评级并没有比申请字段多提供多少增量信息。</p>
<h3>3. 规则与模型不是替代关系，是分工关系</h3>
<p>规则挡欺诈、破产、多头借贷这类<b>低频但高损失</b>的事件（非线性、模型难稳定学到）；模型负责剩余人群的排序。从"仅规则"到"规则 + 阈值"：放款量只少 3%，坏账率再降 0.79pct，每笔收益再涨 61 元。</p>

<h2>八、局限（写清楚比藏起来重要）</h2>
<table>
<tr><td><b>样本选择偏差</b></td><td>只观测到已放款客户，被拒绝的申请没有标签；上线前需用 reject inference（打包法/加权法）修正。</td></tr>
<tr><td><b>利润模型简化</b></td><td>LGD 固定 75%、资金成本 5%/年，未含获客成本、提前还款、催收成本。</td></tr>
<tr><td><b>测试期较短</b></td><td>仅 2011 年半年，属低违约的温和期；跨周期（如 2008）未验证。</td></tr>
<tr><td><b>特征受限</b></td><td>本数据集缺 FICO 与央行征信变量，真实业务中这两类最强。</td></tr>
</table>

<p style="margin-top:40px;color:var(--grey);font-size:12.5px;border-top:1px solid var(--line);padding-top:14px">
数据来源：LendingClub 公开发布的 2007–2011 贷款级数据（LoanStats3a）。代码、评分卡分值表与全部指标见仓库
<code>src/</code>、<code>reports/</code>。仅用于方法论演示，不构成授信建议。</p>

</div></body></html>"""

out = C.REP_DIR / "项目报告.html"
out.write_text(html, encoding="utf-8")
print(out, round(out.stat().st_size / 1024), "KB")
