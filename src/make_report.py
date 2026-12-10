# -*- coding: utf-8 -*-
"""生成自包含 HTML 报告（图片内嵌 base64，可直接发微 credit/手机看）。"""
import base64
import json

import pandas as pd

import config as C

_m = C.REP_DIR / "metrics.json"
if not _m.exists():
    _m = C.REP_DIR / "core.json"
M = json.loads(_m.read_text(encoding="utf-8"))


def rd(name):
    return pd.read_csv(C.REP_DIR / name)


def img(name):
    b = (C.FIG_DIR / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(b).decode()


def tbl(df, pct_cols=(), money_cols=(), bold_rows=(), cls=""):
    cols = list(df.columns)
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = ""
    for i, (_, r) in enumerate(df.iterrows()):
        tds = ""
        for c in cols:
            v = r[c]
            if c in pct_cols and isinstance(v, (int, float)):
                s = f"{v*100:.1f}%"
            elif c in money_cols and isinstance(v, (int, float)):
                s = f"{v:,.0f}"
            elif isinstance(v, float):
                s = f"{v:,.4f}" if abs(v) < 10 else f"{v:,.1f}"
            else:
                s = str(v)
            tds += f"<td class='{'n' if c not in ('评级','档位','情景','方案','类别','规则','口径','变量','月份','q','首要原因','策略') else ''}'>{s}</td>"
        body += f"<tr class='{'best' if i in bold_rows else ''}'>{tds}</tr>"
    return f"<table class='{cls}'><tr>{head}</tr>{body}</table>"


perf = M["模型表现"]
rule = M["规则层"]
ops = M["运营阈值"]
disc = M["区分度"]["评分卡"]
lift_g = rd("lift_table.csv")
calib = rd("calibration.csv")
vif = rd("vif.csv")
csi = rd("csi.csv")
menu = rd("strategy_menu.csv")
lim = rd("limit_compare.csv")
limb = rd("limit_band.csv")
price = rd("pricing_grade.csv")
swap = rd("swap_set.csv")
stress_port = rd("stress_portfolio.csv")
stress_bands = rd("stress_bands.csv")
rej_bands = rd("reject_bands.csv")
reason = rd("reason_dist.csv")
mon = rd("monitor_monthly.csv")
vintage = rd("vintage.csv")
rules_t = rd("rules.csv")
scorecard = rd("scorecard.csv")

# 策略菜单高亮 11% 那一行
best_row = tuple(i for i, v in enumerate(menu["目标坏账率"]) if round(v, 2) == 0.11)

stress_bands_p = stress_bands.pivot(index="档位", columns="情景", values="期望收益率") \
    .reset_index().round(4)

html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>信贷风控全流程 · 王驰</title>
<style>
:root{{--navy:#1f3864;--red:#c00000;--grey:#6b7280;--line:#e5e7eb;--bg:#fbfbfd}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:#1f2328;
 font:15px/1.75 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:900px;margin:0 auto;padding:44px 28px 90px;background:#fff}}
h1{{font-size:28px;line-height:1.35;color:var(--navy);margin:0 0 6px;letter-spacing:-.3px}}
.sub{{color:var(--grey);font-size:13.5px;margin-bottom:8px}}
h2{{font-size:17.5px;color:var(--navy);margin:40px 0 12px;padding-bottom:7px;border-bottom:2px solid var(--navy)}}
h3{{font-size:14.5px;margin:24px 0 8px;color:#243b6b}}
p{{margin:9px 0}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin:10px 0 6px}}
th{{background:#f3f5f9;color:#33415c;font-weight:600;text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);white-space:nowrap}}
td{{padding:6px 9px;border-bottom:1px solid var(--line)}}
td.n{{text-align:right;font-variant-numeric:tabular-nums}}
tr.best td{{background:#f0f5ff;font-weight:600}}
img{{width:100%;border:1px solid var(--line);border-radius:6px;margin:10px 0}}
.kpi{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0 8px}}
.kpi div{{background:#f5f7fb;border-radius:8px;padding:14px 12px;text-align:center}}
.kpi b{{display:block;font-size:21px;color:var(--navy);font-variant-numeric:tabular-nums}}
.kpi span{{font-size:11.5px;color:var(--grey)}}
.note{{background:#fdf7e8;border-left:3px solid #bf9000;padding:11px 14px;font-size:13.5px;margin:14px 0;border-radius:0 6px 6px 0}}
.quote{{background:#f5f7fb;border-left:3px solid var(--navy);padding:12px 15px;font-size:13.5px;margin:14px 0;border-radius:0 6px 6px 0}}
.warn{{background:#fdf0f0;border-left:3px solid var(--red);padding:11px 14px;font-size:13.5px;margin:14px 0;border-radius:0 6px 6px 0}}
code{{background:#f1f3f6;padding:1px 5px;border-radius:4px;font-size:12.5px}}
ol li,ul li{{margin:5px 0}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
@media(max-width:680px){{.kpi{{grid-template-columns:repeat(2,1fr)}}.two{{grid-template-columns:1fr}}}}
@media print{{body{{background:#fff}}.wrap{{padding:0}}}}
</style></head><body><div class="wrap">

<h1>消费信贷风控全流程：从规则到上线的策略分析</h1>
<div class="sub">LendingClub 2007–2011 · 39,786 条已结清贷款 · 王驰 · 2026.12</div>
<div class="sub">数据清洗 → 规则漏斗 → WOE 评分卡 → LightGBM 对照 → 跨期验证 → 阈值/额度/定价 → 压力测试 → 拒绝推断 → 拒绝原因码 → 上线监控</div>

<p>这不是一个"跑个 AUC 的 Kaggle 项目"。它模拟一个风控策略 analyst 的完整交付：<b>把模型翻译成能上线的决策规则，并算出每一种选择值多少钱。</b></p>

<div class="kpi">
  <div><b>{disc['AUC']:.3f}</b><span>跨年 OOT AUC</span></div>
  <div><b>{disc['KS']:.3f}</b><span>KS（95%CI {disc['KS_CI'][0]:.2f}–{disc['KS_CI'][1]:.2f}）</span></div>
  <div><b>{M['校准检验']['p值']:.2f}</b><span>校准检验 p 值</span></div>
  <div><b>{ops['放款收益率']*100:.1f}%</b><span>运营策略放款收益率</span></div>
</div>

<h2>一、结论先行</h2>
<ol>
<li><b>模型足够好、也足够稳</b>：跨年 OOT AUC {disc['AUC']:.3f}、Gini {disc['Gini']:.3f}、KS {disc['KS']:.3f}；校准检验 p={M['校准检验']['p值']:.2f}，十档预期坏账率与实际坏账率的偏差倍数在 0.94–1.13 之间，<b>可以直接当 PD 用</b>。</li>
<li><b>在这段样本里，"拒人"不是最优解</b>：把坏账率从 15.6% 压到 11% 需要牺牲 30% 的量，总收益从 1,107 万降到 502 万。因为高风险段的高利率足以覆盖其损失——这是 2007–2011 年美国 P2P 信贷的真实特征。</li>
<li><b>真正的策略空间在"定价"和"额度"</b>：21% 的贷款实际处于负息差；压力情景下最先亏损的是 AAA/A 档（利差只有 1–2 个点），而不是最差档。</li>
<li><b>硬规则是可以被量化定价的</b>：规则挡掉了 {M['置换分析']['swap_out_笔数']:,} 个模型认为可放款的客户（占 {M['置换分析']['swap_out_占比']*100:.1f}%），他们若放款能带来 {M['置换分析']['若放款净收益万元'] if '若放款净收益万元' in M['置换分析'] else M['置换分析']['swap_out_若放款净收益万元']:.0f} 万收益。规则该不该留，取决于你愿不愿意花钱买这条红线。</li>
<li><b>模型外推到"被拒人群"会系统性低估风险</b>：平台自己拒绝的 2,749 条贷款实际坏账率 {M['拒绝推断']['汇总']['被拒样本实际坏账率']*100:.1f}%，模型给这些人的平均 PD 只有 {M['拒绝推断']['汇总']['模型给被拒人群的平均PD']*100:.1f}%，低估近 9 个百分点——这就是 reject inference 存在的理由。</li>
</ol>

<h2>二、数据与口径</h2>
<p>原始文件 <code>LoanStats3a.csv</code>（42,536 条，含首行免责声明与末两行脚注）。清洗规则：</p>
<ul>
<li><b>只保留成熟样本</b>：<code>Fully Paid</code> / <code>Charged Off</code>。剔除 <code>Current / Late / In Grace</code> —— 结局未发生，混进去会系统性低估坏账率。</li>
<li><b>剔除平台政策拒绝样本</b>（{M['数据']['n_raw']-M['数据']['n_labeled']:,} 条，另存用于拒绝推断）：客群口径不同。</li>
<li><b>时间字段</b> <code>issue_d</code> 是 <code>Dec-2011</code>（<code>%b-%Y</code>），写成 <code>%b-%y</code> 会让整条时间切分失效。</li>
<li><b>派生比率</b>：<code>lti</code>（额度/收入）、<code>installment_to_inc</code>（月供/月收入）、<code>revol_bal_to_inc</code>、<code>open_acc_ratio</code>。</li>
</ul>
{tbl(pd.DataFrame([
    dict(分组="训练", 时间="2007-01 ~ 2010-12", 样本量=f"{M['切分']['train']:,}", 坏账率=f"{M['数据']['bad_rate']*100:.2f}%"),
    dict(分组="验证", 时间="2011 H1", 样本量=f"{M['切分']['valid']:,}", 坏账率="14.61%"),
    dict(分组="测试（OOT）", 时间="2011 H2", 样本量=f"{M['切分']['test']:,}", 坏账率="15.60%"),
]))}

<h2>三、规则漏斗：规则到底值多少钱</h2>
{tbl(rules_t, pct_cols=("命中率","命中样本坏账率","捕获坏样本占比","误杀好客户占比"))}
<p>合并效果（测试集）：拒绝 <b>{rule['规则拒绝率']*100:.1f}%</b> 的申请，拒绝组坏账率 <b>{rule['拒绝组坏账率']*100:.1f}%</b>
（全量的 {rule['拒绝组风险倍数']} 倍），捕获 {rule['坏账捕获率']*100:.1f}% 的坏样本，误杀 {rule['好客户误杀率']*100:.1f}% 的好客户，
剩余池坏账率降到 {rule['剩余池坏账率']*100:.1f}%。</p>
<div class="note"><b>规则的杀伤力有限，但它的成本可以被算清楚。</b>拒绝掉四分之一客户，坏账率只从 15.6% 降到 13.5%，代价是误杀近 23% 的好客户。规则的价值不在"降坏账"，而在"守住不能被概率定价的红线"（欺诈、破产、多头借贷）。</div>

<h2>四、评分卡：分箱、IV 与分值表</h2>
<p>手写卡方分箱（相邻箱卡方 p&lt;0.02 停止合并、最小箱占比 5%、缺失单独成箱），WOE 编码后入模，转标准评分卡（基准 600 / PDO=50 / 基准赔率 20:1）。</p>
<p>入模 10 个变量：<b>{'、'.join(M['入模变量'])}</b>。完整分值表（{len(scorecard)} 行）在 <code>reports/scorecard.csv</code>，可直接交给开发实现。</p>
<img src="{img('01_特征IV排序.png')}" alt="IV">
<div class="quote"><b>为什么 <code>delinq_2yrs</code> 这类"教科书强变量"IV 只有 0.0007？</b>
因为平台已经用这条规则筛过一遍。<b>在已放款客群上，被前置规则过滤掉的变量会失去区分度</b>——这是样本选择偏差最直观的证据。</div>

<h2>五、模型表现与验证</h2>
{tbl(pd.DataFrame(perf))}
<p>评分卡训练/测试几乎无衰减（{perf[0]['训练AUC']:.4f} → {perf[0]['测试AUC']:.4f}），这是它在强监管行业活到今天的原因；
LightGBM 只多 0.007 AUC，代价是可解释性与持续监控成本。</p>
<img src="{img('03_KS曲线.png')}" alt="KS">

<h3>5.1 区分度与十分位提升</h3>
<p>Gini {disc['Gini']:.3f}，KS {disc['KS']:.3f}（bootstrap 95% CI {disc['KS_CI'][0]:.3f}–{disc['KS_CI'][1]:.3f}）。
最差 10% 客户坏账率 {lift_g['坏账率'].iloc[0]*100:.1f}%，是最好 10%（{lift_g['坏账率'].iloc[-1]*100:.1f}%）的 {lift_g['坏账率'].iloc[0]/lift_g['坏账率'].iloc[-1]:.1f} 倍。</p>
{tbl(lift_g.head(5).assign(坏账率=lambda d: d['坏账率'].round(4)), pct_cols=("坏账率","累计捕获坏账","累计人数占比"))}

<h3>5.2 校准度（能不能当 PD 用）</h3>
<p>按模型 PD 十等分，比较预期坏账率与实测坏账率。Hosmer-Lemeshow 统计量 {M['校准检验']['HL统计量']}，p = {M['校准检验']['p值']}，<b>{M['校准检验']['结论']}</b>。</p>
{tbl(calib.assign(**{c: calib[c].round(4) for c in ['预期坏账率','实际坏账率','CI下限','CI上限','偏差']}), pct_cols=("预期坏账率","实际坏账率","CI下限","CI上限","偏差"))}
<img src="{img('09_校准曲线.png')}" alt="校准">

<h3>5.3 稳定性</h3>
<div class="two">
<div><p>分数 PSI：2011H1 <b>{M['PSI']['2011H1']:.4f}</b>，2011H2 <b>{M['PSI']['2011H2']:.4f}</b>，均在稳定区（&lt;0.1）。</p>
{tbl(csi.head(5))}</div>
<div><p>VIF 最大 {M['VIF最大']:.2f}（阈值 5），无严重共线性。</p>
{tbl(vif.head(5))}</div>
</div>
<div class="note"><b>一个 RSS 信息：</b>特征 <code>term</code> 的 CSI 达到 {float(csi.iloc[0]['CSI']):.3f}（&gt;0.1，判定"关注"）——
说明 2011 年 60 个月期产品的占比明显上升。这个信号在下面的 Vintage 分析里得到了印证。</div>

<h2>六、Vintage：放款批次质量</h2>
<img src="{img('08_Vintage放款批次.png')}" alt="Vintage">
<p>2011 年各季度的已成熟坏账率：Q1 {vintage.iloc[-4]['坏账率(已成熟)']*100:.1f}% → Q4 {vintage.iloc[-1]['坏账率(已成熟)']*100:.1f}%，
同时平均票面利率从 {vintage.iloc[-4]['平均利率']:.2f}% 升到 {vintage.iloc[-1]['平均利率']:.2f}%。
<b>客群在恶化：要么是主动下沉、要么是获客质量下降。</b>这与 12 月分数 PSI 升到 0.208 的监控告警是同一件事的两个侧面。</p>

<h2>七、策略层：阈值、额度、定价</h2>
<h3>7.1 阈值不是"最优点"，而是一张菜单</h3>
<p>策略会上的问题永远是"坏账率要压到多少"，不是"收益最大是多少"。所以给出一张<b>目标坏账率 → 代价</b>的菜单：</p>
{tbl(menu.assign(目标坏账率=lambda d: d['目标坏账率'].round(4)), pct_cols=("目标坏账率","通过率","实际坏账率","放款收益率"), money_cols=("放款金额万元","每笔净收益元","总净收益万元"), bold_rows=best_row)}
<img src="{img('05_阈值权衡曲线.png')}" alt="阈值">
<div class="note"><b>读法：</b>要把坏账率压到 11%，需要把分数线定在 {ops['cutoff']:.0f}，通过率降到 {ops['通过率']*100:.0f}%，
总收益从 1,107 万降到 502 万——<b>每降低 1 个百分点的坏账率，大约要付出 125 万收益</b>。这就是"风险偏好"的价格标签。</div>

<h3>7.2 额度：低分收紧、高分放宽</h3>
<img src="{img('15_额度策略.png')}" alt="额度">
{tbl(limb, pct_cols=("触顶比例","坏账率"))}
<p>按风险分层授信后，{M['额度']['触顶比例']*100:.1f}% 的申请会被限额，敞口下降 17%，
但<b>总收益同步下降 20%</b>——因为在当前定价下，这些客户是赚钱的。额度策略只有在两种情况下才成立：
① 定价跟不上风险；② 压力情景下需要主动收缩。下面的压力测试给出第二种情况的证据。</p>

<h3>7.3 定价：谁在被"贱卖"</h3>
{tbl(price, pct_cols=("占比","预期PD","实际坏账率"))}
<p>全部评级的实际利率都高于盈亏平衡利率，平均净息差 {price['净息差'].mean():.2f} 个点。
但<b>{M['定价']['组合']['负息差笔数占比']*100:.1f}% 的贷款（金额占比 {M['定价']['组合']['负息差金额占比']*100:.1f}%）实际处于负息差</b>
——因为同一评级内部的 PD 差异被"一刀切"的利率抹平了。这是最直接的提价空间。</p>

<h3>7.4 Swap-set：规则挡掉了谁</h3>
{tbl(swap, pct_cols=("占比","坏账率","占全量坏账比"))}
<p>在运营阈值 {ops['cutoff']:.0f} 分下，规则额外挡掉 {M['置换分析']['swap_out_笔数']:,} 个客户（占 {M['置换分析']['swap_out_占比']*100:.1f}%）。
他们的坏账率 {M['置换分析']['swap_out_坏账率']*100:.1f}% 略高于被保留人群，
但整体仍是赚钱的——若放款可贡献 {M['置换分析']['swap_out_若放款净收益万元']:.0f} 万收益，
代价是多承担 {M['置换分析']['swap_out_占坏账比']*100:.1f}% 的坏账。<b>这条红线值不值这个价，是业务决策，不是模型决策。</b></p>

<h2>八、压力测试：谁会先亏</h2>
{tbl(stress_port[['情景','期望每笔净收益元','期望收益率']].assign(期望收益率=lambda d: d['期望收益率'].round(4)), pct_cols=("期望收益率",), money_cols=("期望每笔净收益元",))}
<div class="two">
<div><img src="{img('10_压力测试热力图.png')}" alt="压力热力图"></div>
<div><img src="{img('11_各档压力情景.png')}" alt="分档压力"></div>
</div>
{tbl(stress_bands_p, pct_cols=tuple(std for std in stress_bands_p.columns if std != "档位"))}
<div class="warn"><b>反直觉但重要：</b>在组合压力情景下，最先由盈转亏的是 <b>A（最高）档</b>（{stress_bands_p[stress_bands_p['档位']=='A(最高)']['组合压力（LGD90% + PD+30% + 资金7%）'].iloc[0]*100:.2f}%），
而不是最差的 E 档。因为优质客户的票面利率只有 9.2%，减去 7% 的资金成本和损失后几乎没有缓冲；
而 E 档 16% 的高利率仍有 1.3 个点的安全垫。
<b>这直接解释了：利率下行或资金成本上行时，银行会先收缩低利率的"优质"产品。</b></div>

<h2>九、拒绝推断：模型看不到的那 2,749 人</h2>
<p>LendingClub 自己拒绝、由外部渠道撮合的贷款有真实结局，正好可以用来检验模型的外推能力。</p>
{tbl(pd.DataFrame([M['拒绝推断']['汇总']]).T.reset_index().rename(columns={'index':'指标',0:'数值'}))}
{tbl(rej_bands.assign(人数占比=lambda d: d['人数占比'].round(4)), pct_cols=("人数占比","实际坏账率","模型PD"))}
<img src="{img('12_拒绝推断分布.png')}" alt="拒绝推断">
<div class="quote"><b>两个结论：</b>① 模型给被拒人群的平均 PD 是 {M['拒绝推断']['汇总']['模型给被拒人群的平均PD']*100:.1f}%，
实际坏账率 {M['拒绝推断']['汇总']['被拒样本实际坏账率']*100:.1f}%，<b>低估约 9 个点</b>；
② 用模糊打包法（fuzzy parcelling）把他们并入训练后，被拒人群的平均 PD 只从 {M['拒绝推断']['训练效果']['被拒人群平均PD_原']*100:.2f}% 动到 {M['拒绝推断']['训练效果']['被拒人群平均PD_打包后']*100:.2f}%，
排序能力也没变（AUC {M['拒绝推断']['训练效果']['原模型AUC']:.4f} → {M['拒绝推断']['训练效果']['打包后AUC']:.4f}）。
<b>这里要诚实：打包法几乎没修正任何东西。</b>原因是它用"现有模型的预测"去给缺失样本贴标签，模型本身的偏差会被原样复制。
真正能修正的做法是拿到<b>全量申请数据（含拒绝决策与拒绝原因）</b>，用分配法或增量法重新估计；
或者上线后拿新客群的真实表现做回测。这个实验的价值不是"修好了"，而是<b>量化了偏差有多大</b>——9 个百分点，足够让一条准入线失效。</div>

<h2>十、拒绝原因码（Adverse Action）</h2>
<p>被拒客户必须拿到可解释的理由。做法是把评分卡分值拆回每个变量，找出低于人群平均最多的三项：</p>
{tbl(reason, pct_cols=("占比",))}
<img src="{img('13_拒绝原因码.png')}" alt="原因码">
<p>示例（前 5 条，完整 200 条见 <code>reports/reason_codes_sample.csv</code>）：</p>
{tbl(rd('reason_codes_sample.csv').head(5)[['评分','模型PD','原因码']])}

<h2>十一、上线后的月度监控</h2>
<img src="{img('14_月度监控.png')}" alt="监控">
{tbl(mon, pct_cols=("坏账率",))}
<div class="note"><b>2011-12 三件事同时发生：</b>分数 PSI 升到 {mon.iloc[-1]['PSI分数']:.3f}（&gt;0.1 触发关注）、平均分从 520 掉到 {mon.iloc[-1]['平均分']:.0f}、
当月坏账率升到 {mon.iloc[-1]['坏账率']*100:.1f}%。如果这是真实生产环境，这个月就该启动<b>模型回测 + 客群结构复盘</b>了。</div>

<h2>十二、局限</h2>
<ol>
<li><b>样本选择偏差</b>：只有已放款客户，被拒申请没有标签。已用 2,749 条政策拒绝样本做量化诊断，但完整的 reject inference 需要全量申请数据。</li>
<li><b>经济性是模拟的</b>：LGD 80%、资金成本 5%、提前还款 25% CPR、违约时点为期限的 40%，都是假设值，已在压力测试里做了敏感性分析。</li>
<li><b>缺少行为数据</b>：只有申请时点快照，无法做行为评分卡、额度提降、催收策略。</li>
<li><b>测试期只有 2011 年半年</b>：属于低违约的温和期，跨周期（2008）表现未验证。</li>
<li><b>特征受限</b>：缺少 FICO 与央行征信变量；真实业务中这两类最强。</li>
</ol>

<h2>十三、复现</h2>
<p><code>pip install -r requirements.txt</code> → <code>python src/download_data.py</code> → <code>python src/main.py</code></p>
<p>全流程约 25 秒，输出 <code>reports/</code>（20+ 张表 + metrics.json）与 <code>figures/</code>（14 张图）。</p>

<p style="margin-top:40px;color:var(--grey);font-size:12.5px;border-top:1px solid var(--line);padding-top:14px">
数据来源：LendingClub 公开发布的 2007–2011 贷款级数据（LoanStats3a）。仅用于方法论演示，不构成授信建议。</p>

</div></body></html>"""

out = C.REP_DIR / "项目报告.html"
out.write_text(html, encoding="utf-8")
print(out, round(out.stat().st_size / 1024), "KB")
