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
