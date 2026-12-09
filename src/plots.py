# -*- coding: utf-8 -*-
"""全部图表：统一配色 + 中文字体。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

import config as C

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.labelcolor"] = "#333333"
plt.rcParams["text.color"] = "#333333"
plt.rcParams["xtick.color"] = "#555555"
plt.rcParams["ytick.color"] = "#555555"

NAVY = "#1f3864"
RED = "#c00000"
GREY = "#8c8c8c"
GOLD = "#bf9000"


def _save(fig, name):
    p = C.FIG_DIR / name
    fig.savefig(p, facecolor="white")
    plt.close(fig)
    return p


def iv_bar(iv_df, name="01_特征IV排序.png"):
    d = iv_df.sort_values("iv_contrib")
    fig, ax = plt.subplots(figsize=(7, max(3, 0.32 * len(d))))
    colors = [NAVY if s else GREY for s in d["selected"]]
    ax.barh(d["var"], d["iv_contrib"], color=colors, height=0.62)
    for x, y in zip(d["iv_contrib"], range(len(d))):
        ax.text(x + 0.004, y, f"{x:.3f}", va="center", fontsize=8, color="#444444")
    ax.axvline(0.02, ls="--", lw=0.9, color=RED)
    ax.axvline(0.5, ls=":", lw=0.9, color=GOLD)
    ax.set_xlabel("IV（信息值）")
    ax.set_title("特征区分度排序（深色入模，浅灰剔除）", fontsize=11, color=NAVY, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    return _save(fig, name)


def ks_curve(y, scores: dict, name="03_KS曲线.png"):
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    palette = {"评分卡(LR+WOE)": NAVY, "LightGBM": RED}
    for label, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        ks = float(np.max(tpr - fpr))
        ax.plot(fpr, tpr, lw=1.8, color=palette.get(label, GREY),
                label=f"{label}　AUC={np.trapezoid(tpr, fpr):.3f}　KS={ks:.3f}")
        ax.plot([0, 1], [0, 1], ls=":", lw=0.9, color="#bbbbbb")
    ax.set_xlabel("累计好客户占比（FPR）")
    ax.set_ylabel("累计坏客户占比（TPR）")
    ax.set_title("KS 曲线 · 跨时间测试集（2011）", fontsize=11, color=NAVY, pad=10)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, name)


def score_dist(y, score, name="04_评分分布.png"):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bins = np.linspace(np.percentile(score, 0.5), np.percentile(score, 99.5), 40)
    ax.hist(score[y == 0], bins=bins, color=NAVY, alpha=0.72, label="好客户", density=True)
    ax.hist(score[y == 1], bins=bins, color=RED, alpha=0.62, label="坏客户", density=True)
    ax.set_xlabel("评分卡分数")
    ax.set_ylabel("密度")
    ax.set_title("好/坏客户评分分布（测试集）", fontsize=11, color=NAVY, pad=10)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, name)


def cutoff_curve(tbl, chosen, name="05_阈值权衡曲线.png"):
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(tbl["cutoff"], tbl["通过率"], color=NAVY, lw=1.9, label="全量通过率")
    ax.plot(tbl["cutoff"], tbl["坏账率"], color=RED, lw=1.9, label="通过客户坏账率")
    ax.set_xlabel("准入分数线 Cut-off（规则通过池内）")
    ax.set_ylabel("比例")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2 = ax.twinx()
    ax2.plot(tbl["cutoff"], tbl["每笔净收益元"], color=GOLD, lw=1.9, ls="--", label="每笔净收益（右轴）")
    ax2.set_ylabel("每笔净收益（元）", color=GOLD)
    ax2.tick_params(axis="y", colors=GOLD)
    ax.axvline(chosen, color="#555555", lw=1.0, ls=":")
    ax.annotate(f"选定 {chosen:.0f} 分", xy=(chosen, 0.5), xytext=(chosen + 5, 0.75),
                fontsize=9, color="#555555",
                arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", frameon=False, fontsize=9)
    ax.set_title("不同 Cut-off 下的通过率 / 坏账率 / 每笔净收益", fontsize=11, color=NAVY, pad=10)
    ax.spines[["top"]].set_visible(False)
    return _save(fig, name)


def psi_year(years, values, name="06_跨年PSI.png"):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    colors = [GREY if v < 0.1 else (GOLD if v < 0.25 else RED) for v in values]
    ax.bar([str(y) for y in years], values, color=colors, width=0.55)
    ax.axhline(0.1, ls="--", lw=0.9, color=GREY)
    ax.axhline(0.25, ls="--", lw=0.9, color=RED)
    for i, v in enumerate(values):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=9, color="#444444")
    ax.set_ylabel("PSI（相对训练期）")
    ax.set_title("模型分数跨年稳定性（PSI < 0.1 为稳定）", fontsize=11, color=NAVY, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, name)


def shap_bar(sv, X, name="07_SHAP归因.png", top=8):
    vals = np.abs(sv).mean(0)
    idx = np.argsort(vals)[-top:]
    fig, ax = plt.subplots(figsize=(6.8, 0.36 * top + 1.4))
    ax.barh([X.columns[i] for i in idx], vals[idx], color=NAVY, height=0.6)
    ax.set_xlabel("平均 |SHAP| 值")
    ax.set_title("LightGBM 关键风险因子（SHAP）", fontsize=11, color=NAVY, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, name)


# ============================== 扩展分析图 ==============================
def vintage_chart(q, name="08_Vintage放款批次.png", min_n=500):
    # 极端小批次（2007 年单季仅几百笔）会让坏账率失真，作图时过滤，完整数据见 reports/vintage.csv
    q = q[q["放款笔数"] >= min_n].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(q))
    ax.bar(x, q["放款笔数"], color="#dde3ee", width=0.72, label="放款笔数")
    ax.set_ylabel("放款笔数")
    ax.set_xticks(x)
    ax.set_xticklabels(q["q"], rotation=60, fontsize=7.5)
    ax.grid(axis="y", alpha=0.2)
    ax2 = ax.twinx()
    ax2.plot(x, q["坏账率(已成熟)"], color=RED, lw=1.8, marker="o", ms=3, label="坏账率(已成熟)")
    ax2.fill_between(x, q["CI下限"], q["CI上限"], color=RED, alpha=0.12, lw=0)
    ax2.set_ylabel("坏账率（95% 置信区间）", color=RED)
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.tick_params(axis="y", colors=RED)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=9, loc="upper left")
    ax.set_title("Vintage：按放款季度的资产质量", fontsize=11, color=NAVY, pad=10)
    ax.spines[["top"]].set_visible(False)
    return _save(fig, name)


def calibration_chart(calib, name="09_校准曲线.png"):
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    lo = min(calib["预期坏账率"].min(), calib["实际坏账率"].min()) * 0.9
    hi = max(calib["预期坏账率"].max(), calib["实际坏账率"].max()) * 1.05
    ax.plot([lo, hi], [lo, hi], ls="--", lw=1.0, color=GREY, label="完美校准")
    ax.errorbar(calib["预期坏账率"], calib["实际坏账率"],
                yerr=[calib["实际坏账率"] - calib["CI下限"],
                      calib["CI上限"] - calib["实际坏账率"]],
                fmt="o", color=NAVY, ms=6, capsize=3, lw=1.2, label="实测（95% CI）")
    for _, r in calib.iterrows():
        ax.annotate(f"{int(r['档位'])}", (r["预期坏账率"], r["实际坏账率"]),
                    textcoords="offset points", xytext=(6, -3), fontsize=8, color=GREY)
    ax.set_xlabel("模型预期坏账率")
    ax.set_ylabel("实际坏账率")
    ax.set_title("校准度：预期 vs 实际（十分档）", fontsize=11, color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, name)


def stress_heatmap(grid, pd_scale=1.0, name="10_压力测试热力图.png"):
    g = grid[grid["PD倍数"] == pd_scale].pivot(index="LGD", columns="资金成本",
                                               values="期望收益率")
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    im = ax.imshow(g.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=0.12)
    ax.set_xticks(range(len(g.columns)))
    ax.set_xticklabels([f"{c:.0%}" for c in g.columns])
    ax.set_yticks(range(len(g.index)))
    ax.set_yticklabels([f"{i:.0%}" for i in g.index])
    ax.set_xlabel("资金成本（年化）")
    ax.set_ylabel("LGD")
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, f"{g.values[i, j]:.1%}", ha="center", va="center",
                    fontsize=10, color="#222222")
    ax.set_title(f"期望收益率 · LGD × 资金成本（PD ×{pd_scale:.1f}）",
                 fontsize=11, color=NAVY, pad=10)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    return _save(fig, name)


def band_stress_bar(bands, name="11_各档压力情景.png"):
    piv = bands.pivot(index="档位", columns="情景", values="期望收益率")
    scen = ["基准", "LGD 升至 90%", "PD 上浮 30%",
            "组合压力（LGD90% + PD+30% + 资金7%）"]
    scen = [s for s in scen if s in piv.columns]
    piv = piv[scen]
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    w = 0.8 / len(scen)
    colors = [NAVY, "#4472c4", GOLD, RED]
    for i, s in enumerate(scen):
        ax.bar(np.arange(len(piv)) + i * w - 0.4 + w / 2, piv[s], width=w * 0.92,
               color=colors[i], label=s)
    ax.axhline(0, color="#444444", lw=0.9)
    ax.set_xticks(range(len(piv)))
    ax.set_xticklabels(piv.index)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("期望收益率")
    ax.set_title("各评分档在不同压力情景下的期望收益率", fontsize=11, color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, name)


def reject_dist(appr_score, rej_score, cutoff=490, name="12_拒绝推断分布.png"):
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    bins = np.linspace(min(appr_score.min(), rej_score.min()),
                       max(appr_score.max(), rej_score.max()), 45)
    ax.hist(appr_score, bins=bins, color=NAVY, alpha=0.62, density=True,
            label=f"已放款人群（n={len(appr_score):,}）")
    ax.hist(rej_score, bins=bins, color=RED, alpha=0.55, density=True,
            label=f"平台已拒绝人群（n={len(rej_score):,}）")
    ax.axvline(cutoff, color=GOLD, ls="--", lw=1.2, label=f"运营阈值 {cutoff:.0f}")
    ax.set_xlabel("评分卡分数")
    ax.set_ylabel("密度")
    ax.set_title("被拒人群在评分卡上的位置（拒绝推断）", fontsize=11, color=NAVY, pad=10)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, name)


def reason_bar(dist, name="13_拒绝原因码.png"):
    d = dist.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.barh(d["首要原因"], d["被拒人数"], color=NAVY, height=0.6)
    for i, (v, p) in enumerate(zip(d["被拒人数"], d["占比"])):
        ax.text(v + max(d["被拒人数"]) * 0.01, i, f"{v:,}（{p:.0%}）",
                va="center", fontsize=9, color="#444444")
    ax.set_xlabel("被拒人数")
    ax.set_title("拒绝的首要原因分布（Top 8）", fontsize=11, color=NAVY, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, name)


def monitor_chart(m, name="14_月度监控.png"):
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    x = np.arange(len(m))
    ax.bar(x, m["PSI分数"], color="#dde3ee", width=0.6, label="分数 PSI")
    ax.axhline(0.1, ls="--", lw=0.9, color=GREY)
    ax.axhline(0.25, ls="--", lw=0.9, color=RED)
    ax.set_ylabel("PSI（相对训练期）")
    ax.set_xticks(x)
    ax.set_xticklabels(m["月份"], rotation=45, fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(x, m["KS"], color=NAVY, lw=1.8, marker="o", ms=3.5, label="KS")
    ax2.axhline(0.20, ls=":", lw=0.9, color=GOLD)
    ax2.set_ylabel("KS", color=NAVY)
    ax2.tick_params(axis="y", colors=NAVY)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=9, loc="upper left")
    ax.set_title("上线后月度监控：稳定性与区分度", fontsize=11, color=NAVY, pad=10)
    ax.spines[["top"]].set_visible(False)
    return _save(fig, name)


def limit_chart(band, name="15_额度策略.png"):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(band))
    w = 0.36
    ax.bar(x - w / 2, band["平均申请额"], width=w, color=GREY, label="平均申请额")
    ax.bar(x + w / 2, band["平均授信额"], width=w, color=NAVY, label="风险分层授信额")
    ax.set_xticks(x)
    ax.set_xticklabels(band["score_band"])
    ax.set_ylabel("金额（元）")
    ax.yaxis.set_major_formatter(lambda v, p: f"{v/10000:.1f}万")
    ax.set_title("额度策略：低分客户授信收紧、高分客户放宽", fontsize=11, color=NAVY, pad=10)
    for i, r in band.iterrows():
        ax.text(i, max(r["平均申请额"], r["平均授信额"]) * 1.02,
                f"触顶 {r['触顶比例']:.0%}", ha="center", fontsize=8, color=RED)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, name)
