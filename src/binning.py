# -*- coding: utf-8 -*-
"""卡方分箱 + WOE/IV 编码（不依赖 scorecardpy，便于讲清每一步）。"""
import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist

EPS = 1e-6


def _counts(y):
    bad = float(np.sum(y == 1))
    good = float(len(y) - bad)
    return good, bad


def woe_iv(good, bad, tot_good, tot_bad):
    dg = max(good, 0) / max(tot_good, EPS)
    db = max(bad, 0) / max(tot_bad, EPS)
    dg, db = max(dg, EPS), max(db, EPS)
    woe = np.log(dg / db)
    iv = (dg - db) * woe
    return woe, iv


def _pair_chi2(g1, b1, g2, b2):
    obs = np.array([[g1, b1], [g2, b2]], dtype=float)
    tot = obs.sum()
    if tot <= 0:
        return 0.0
    e = np.outer(obs.sum(1), obs.sum(0)) / tot
    if (e <= 0).any():
        return 0.0
    return float(((obs - e) ** 2 / e).sum())


def chi2_merge(x, y, max_bins=5, min_share=0.05, alpha=0.02, max_quantiles=20):
    """相邻卡方合并：先分位数粗分，再反复合并最相似的两箱，直到区分显著且箱数达标。"""
    x = pd.Series(x).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True).astype(int)
    xv, yv = x[~x.isna()], y[~x.isna()]
    n = len(xv)
    if n < 50 or xv.nunique() <= 1:
        return "const", None

    q = np.unique(np.nanquantile(xv, np.linspace(0, 1, max_quantiles + 1)))[1:-1]
    if len(q) == 0:
        return "const", None
    edges = np.unique(np.r_[-np.inf, q, np.inf])

    while len(edges) - 1 > 2:
        k = len(edges) - 1
        idx = pd.cut(xv, bins=edges, labels=False, include_lowest=True).astype(int)
        tab = pd.DataFrame({"b": idx.values, "y": yv.values}) \
            .groupby("b")["y"].agg(["count", "sum"]).reindex(range(k)).fillna(0)
        good = (tab["count"] - tab["sum"]).values
        bad = tab["sum"].values
        share = tab["count"].values / max(n, 1)

        if share.min() < min_share:          # 小箱强制合并
            i = int(np.argmin(share))
            if i == 0:
                edges = np.delete(edges, 1)
            elif i == k - 1:
                edges = np.delete(edges, k - 1)
            else:
                edges = np.delete(edges, i if share[i - 1] <= share[i + 1] else i + 1)
            continue

        best_i, best_chi = 0, np.inf       # 最相似的相邻两箱
        for i in range(k - 1):
            c = _pair_chi2(good[i], bad[i], good[i + 1], bad[i + 1])
            if c < best_chi:
                best_i, best_chi = i, c

        if k <= max_bins and float(chi2_dist.sf(best_chi, 1)) < alpha:
            break
        edges = np.delete(edges, best_i + 1)

    return "num", edges


class Binner:
    """逐步拟合：先定箱体，再用训练集算 WOE；验证/测试集只做映射。"""

    def __init__(self, num_cols, cat_cols, max_bins=5, min_share=0.05,
                 min_iv=0.02, max_iv=0.6, alpha=0.02):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.max_bins = max_bins
        self.min_share = min_share
        self.min_iv = min_iv
        self.max_iv = max_iv
        self.alpha = alpha
        self.spec = {}
        self.maps = {}
        self.table_ = None

    # ---------- fit
    def fit(self, df, y):
        y = pd.Series(y).reset_index(drop=True)
        tot_good, tot_bad = _counts(y)
        rows = []

        for c in self.num_cols:
            kind, edges = chi2_merge(df[c], y, self.max_bins, self.min_share, self.alpha)
            if kind == "const":
                continue
            self.spec[c] = ("num", edges)
            b = self._bucket_num(df[c], edges)
            iv = 0.0
            for label in sorted(b.unique()):
                m = (b == label).values
                g, bd = _counts(y[m])
                w, i_ = woe_iv(g, bd, tot_good, tot_bad)
                self.maps.setdefault(c, {})[label] = w
                iv += i_
                rows.append(dict(var=c, bin=str(label), cnt=int(m.sum()),
                                 bad=int(bd), bad_rate=round(bd / max(m.sum(), 1), 4),
                                 woe=round(w, 4), iv_contrib=round(i_, 4), type="num"))
            rows.append(dict(var=c, bin="__IV__", cnt=len(y), bad=int(bd), bad_rate=np.nan,
                             woe=np.nan, iv_contrib=round(iv, 4), type="num"))

        for c in self.cat_cols:
            if c not in df.columns:
                continue
            s = df[c].astype(str)
            vc = s.value_counts(normalize=True)
            keep = set(vc[vc >= 0.02].index)
            s2 = s.where(s.isin(keep), "OTHER")
            # 该列全部为 OTHER 时放弃
            if s2.nunique() <= 1:
                continue
            self.spec[c] = ("cat", sorted(keep))
            iv = 0.0
            for label in sorted(s2.unique()):
                m = (s2 == label).values
                g, bd = _counts(y[m])
                w, i_ = woe_iv(g, bd, tot_good, tot_bad)
                self.maps.setdefault(c, {})[label] = w
                iv += i_
                rows.append(dict(var=c, bin=str(label), cnt=int(m.sum()),
                                 bad=int(bd), bad_rate=round(bd / max(m.sum(), 1), 4),
                                 woe=round(w, 4), iv_contrib=round(i_, 4), type="cat"))
            rows.append(dict(var=c, bin="__IV__", cnt=len(y), bad=int(bd), bad_rate=np.nan,
                             woe=np.nan, iv_contrib=round(iv, 4), type="cat"))

        self.table_ = pd.DataFrame(rows)
        # 按 IV 淘汰弱变量 / 疑似泄漏的强变量
        ivs = self.table_[self.table_["bin"] == "__IV__"].set_index("var")["iv_contrib"]
        self.all_iv_ = {k: round(float(v), 4) for k, v in ivs.to_dict().items()}
        self.selected_ = [v for v in ivs.sort_values(ascending=False).index
                          if self.min_iv <= ivs[v] <= self.max_iv]
        self.dropped_ = {v: round(float(ivs[v]), 4) for v in ivs.index
                         if v not in self.selected_}
        return self

    # ---------- transform
    @staticmethod
    def _bucket_num(s, edges):
        s = pd.Series(s).reset_index(drop=True)
        b = pd.cut(s, bins=edges, labels=False, include_lowest=True)
        out = pd.Series(["MISSING"] * len(s), dtype=object)
        ok = b.notna()
        out[ok] = b[ok].astype(int).astype(str)
        return out.astype(str)

    def transform(self, df):
        out = pd.DataFrame(index=df.index)
        for c in self.selected_:
            kind, _ = self.spec[c]
            if kind == "num":
                b = self._bucket_num(df[c], self.spec[c][1])
                b.index = df.index
            else:
                s = df[c].astype(str)
                b = s.where(s.isin(self.spec[c][1]), "OTHER")
            mp = self.maps[c]
            default = mp.get("MISSING", 0.0)
            out[f"woe_{c}"] = b.map(mp).fillna(default).astype(float)
        return out

    def labels(self, df):
        """返回每个入模变量的分箱标签（用于把评分翻译成拒绝原因）。"""
        out = pd.DataFrame(index=df.index)
        for c in self.selected_:
            kind = self.spec[c][0]
            if kind == "num":
                v = self._bucket_num(df[c], self.spec[c][1])
                v.index = df.index
            else:
                series = df[c].astype(str)
                v = series.where(series.isin(self.spec[c][1]), "OTHER")
            out[c] = v
        return out

    def iv_summary(self):
        t = self.table_[self.table_["bin"] == "__IV__"].copy()
        t = t[["var", "iv_contrib", "type"]].sort_values("iv_contrib", ascending=False)
        t["selected"] = t["var"].isin(self.selected_)
        t["strength"] = pd.cut(t["iv_contrib"], [-1, 0.02, 0.1, 0.3, 0.5, 99],
                               labels=["无效", "弱", "中", "强", "疑似泄漏"])
        return t.reset_index(drop=True)
