"""
Stage 5: manuscript tables (csv) and figures (png and pdf).

Reads the results of stages 1 to 4 and writes to <results root>/Comparison/.
Errors are noise-corrected RMSE, sqrt(max(RMSE^2 - sigma_noise^2, 0)). Each
zero-shot transfer gets a class:
  S  within the source limit  (shot-grouped CV of mould A)
  P  within the period limit  (withheld production periods of mould A)
  M  beyond both
Both limits are the reference RMSE + 3 SD over bootstrap batches of mould A
with the shot count of the target batch.

Figure files carry the figure number of the manuscript. Fig. 4 (KAN and MLP
schematic) was drawn by hand and is not produced here.

  python P7_Compare_FeatureSets.py --results-root <folder> --data-dir <folder>
"""
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import p7_common as C                                                # noqa: E402

SPACES = list(C.FEATURE_SPACES)
SPACE_LABEL = {"raw": "Raw", "dimensionless": "Dimensionless", "standardised": "Standardised"}
NETS = list(C.NETWORKS)
NET_LABEL = C.NETWORK_LABEL
CHARS = C.CHARACTERISTICS
MOULD_COLORS = {"A": "#52514e", "B": "#2a78d6", "C": "#eb6834", "D": "#1baf7a"}
NET_COLORS = {"KAN": "#1f5fa8", "MLPN": "#c2410c"}
NET_MARKERS = {"KAN": "o", "MLPN": "s"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
BAND = "#d5ead8"
PERIOD_COLOR = "#b3261e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
                     "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def label(ch):
    return C.CHAR_META[ch]["label"]


def unit(ch):
    return C.CHAR_META[ch]["report_unit"]


def style_axis(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.5, ls="-")
    ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)
    ax.set_axisbelow(True)


def headroom(ax, frac=0.18):
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * frac)


# =============================================================================
# LOADING
# =============================================================================
def load_all(root):
    R = {}
    for sp in SPACES:
        d = os.path.join(root, sp)
        r = {k: pd.read_csv(os.path.join(d, "CrossMould", f"CrossMould_{k}.csv"),
                            dtype={"shot": str})
             for k in ("Metrics", "Predictions", "Shift", "Sweep", "SweepObserved",
                       "DistanceThesis", "Trust", "TargetData", "Blocks")}
        r["MouldA"] = pd.read_csv(os.path.join(d, "MouldA", "A_NestedCV_Summary.csv"))
        r["OOF"] = {ch: pd.read_csv(os.path.join(d, "MouldA", ch, f"{ch}_OOF_Predictions.csv"),
                                    dtype={"__shot": str}) for ch in CHARS}
        r["Params"] = {ch: pd.read_csv(os.path.join(d, "MouldA", ch, f"{ch}_FinalHyperparameters.csv"))
                       for ch in CHARS}
        r["Features"] = {ch: json.load(open(os.path.join(d, "Models", ch, f"{ch}_KAN_meta.json")))["features"]
                         for ch in CHARS}
        clip = os.path.join(d, "CrossMould", "CrossMould_Clip.csv")
        r["Clip"] = pd.read_csv(clip) if os.path.exists(clip) else pd.DataFrame()
        r["ModelDir"] = os.path.join(d, "Models")
        R[sp] = r
    tdir = os.path.join(root, "Temporal")
    T = {k: pd.read_csv(os.path.join(tdir, f"Temporal_{k}.csv"), dtype={"shot": str})
         for k in ("Summary", "Limits", "Periods", "FewShot", "Lots", "Predictions")}
    fdir = os.path.join(root, "FewShot")
    F = {k: pd.read_csv(os.path.join(fdir, f"FewShot_{k}.csv")) for k in ("Runs", "Summary", "Gate")}
    return R, T, F


def cat(R, key):
    return pd.concat([R[sp][key] for sp in R], ignore_index=True)


def period_limit(T, ch, space, model, n_shots):
    """Three-sigma limit of the withheld-period reference for a batch of n_shots."""
    sp = "raw" if space == "standardised" else space
    L = T["Limits"]
    L = L[(L.characteristic == ch) & (L.feature_space == sp) & (L.model == model)]
    n = int(min(max(5, 5 * round(n_shots / 5)), L.n_target_shots.max()))
    r = L[L.n_target_shots == n].iloc[0]
    return float(r.rmse_A_period_corrected), float(r.limit_period)


def classify(rmse, lim_s, lim_p):
    return "S" if rmse <= lim_s else ("P" if rmse <= lim_p else "M")


# =============================================================================
# TABLES
# =============================================================================
def table_data(R):
    rows = []
    raw = R["raw"]
    for ch in CHARS:
        sc = C.CHAR_META[ch]["scale"]
        a = raw["MouldA"][(raw["MouldA"].characteristic == ch) & (raw["MouldA"].model == "KAN")].iloc[0]
        mean_a = raw["OOF"][ch]["__y"].mean() * sc
        rows.append(dict(characteristic=ch, mould="A", parts=int(a.n), shots=int(a.n_shots),
                         mean=mean_a, sd=a.sd_response, sigma_noise=a.sigma_noise))
        M = raw["Metrics"]
        for m in C.TARGET_MOULDS:
            r = M[(M.characteristic == ch) & (M.mould == m) & (M.variant == "full") & (M.model == "KAN")].iloc[0]
            td = raw["TargetData"]
            td = td[(td.characteristic == ch) & (td.mould == m)].iloc[0]
            rows.append(dict(characteristic=ch, mould=m, parts=int(r.n_parts), shots=int(r.n_shots),
                             mean=td["mean"], sd=r.sd_response, sigma_noise=r.sigma_noise))
    return pd.DataFrame(rows)


def n_parameters_member(model_dir, ch, net):
    """Trainable parameters of one member of the deployment ensemble."""
    p = os.path.join(model_dir, ch, f"{ch}_{net}_bundle.joblib")
    if not os.path.exists(p):
        return np.nan
    import joblib
    est = joblib.load(p)["estimator"]
    return int(round(est.n_parameters() / max(len(est.members), 1)))


def table_source(R):
    rows = []
    for ch in CHARS:
        for sp in SPACES:
            A = R[sp]["MouldA"]
            P = R[sp]["Params"][ch]
            for net in NETS:
                a = A[(A.characteristic == ch) & (A.model == net)].iloc[0]
                prm = json.loads(P[P.model == net].params.iloc[0]) if "params" in P else {}
                n_par = n_parameters_member(R[sp]["ModelDir"], ch, net)
                rows.append(dict(characteristic=ch, feature_space=sp, model=net,
                                 n_features=len(R[sp]["Features"][ch]),
                                 features=";".join(R[sp]["Features"][ch]),
                                 hidden=str(tuple(prm.get("hidden_dims", ()))),
                                 grid=prm.get("n_grid", np.nan),
                                 rmse=a.rmse_corrected, rmse_observed=a.rmse,
                                 rmse_seed_min=C.corrected_rmse(a.rmse_seed_min, a.sigma_noise),
                                 rmse_seed_max=C.corrected_rmse(a.rmse_seed_max, a.sigma_noise),
                                 sd_response=a.sd_response, sigma_noise=a.sigma_noise,
                                 threshold=a.threshold, capable=bool(a.rmse_corrected < a.threshold),
                                 n_parameters_member=n_par))
    return pd.DataFrame(rows)


def table_zero_shot(R, T):
    """Zero-shot rows per network, space and target mould, including the
    first10 and clipped variants, with both limits and the class."""
    rows = []
    for sp in SPACES:
        M = R[sp]["Metrics"]
        if len(R[sp]["Clip"]):
            M = pd.concat([M, R[sp]["Clip"]], ignore_index=True)
        if "share_parts_clipped" not in M:
            M["share_parts_clipped"] = np.nan
        for r in M[M.mould != "A"].itertuples():
            if r.variant not in ("full", "first10", "clipped"):
                continue
            ref_p, lim_p = period_limit(T, r.characteristic, sp, r.model, r.n_shots)
            rows.append(dict(characteristic=r.characteristic, feature_space=sp, variant=r.variant,
                             model=r.model, mould=r.mould, n_shots=r.n_shots, rmse=r.rmse_corrected,
                             rmse_observed=r.rmse,
                             rmse_seed_min=r.rmse_corrected_seed_min, rmse_seed_max=r.rmse_corrected_seed_max,
                             rmse_A=r.rmse_A_corrected, limit_source=r.transfer_limit,
                             rmse_A_period=ref_p, limit_period=lim_p,
                             dr=r.rmse_corrected / r.rmse_A_corrected, dr_period=r.rmse_corrected / ref_p,
                             bias=r.bias, bias_share=r.bias_share_of_mse,
                             sd_target=r.sd_response,
                             sigma_noise=r.sigma_noise, coverage=r.coverage_mean,
                             threshold=r.threshold, share_parts_clipped=r.share_parts_clipped,
                             cls=classify(r.rmse_corrected, r.transfer_limit, lim_p)))
    return pd.DataFrame(rows)


def coverage_limit_eq11(oof, n_shots, n_boot=2000, seed=C.RANDOM_STATE + 11):
    """Eq. (11): lower three-sigma limit of the mean out-of-fold coverage of
    mould A for a batch of n_shots shots."""
    s = oof.groupby("__shot")["kan_coverage"].agg(["sum", "size"]).values
    rng = np.random.RandomState(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.randint(0, len(s), n_shots), minlength=len(s))
        means[b] = (w @ s[:, 0]) / (w @ s[:, 1])
    mu = float(oof["kan_coverage"].mean())
    return mu, mu - 3.0 * float(np.std(means, ddof=1))


def auroc(score, label):
    """AUROC of a score for a binary label (ties count one half)."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if not len(pos) or not len(neg):
        return np.nan
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def table_gate(R, T, Z):
    """Batch coverage of each zero-shot KAN transfer and of the withheld periods
    of mould A, checked against two lower limits:
      eq11        Eq. (11)
      calibrated  the lowest coverage of a withheld period of mould A"""
    P = T["Periods"]
    P = P[P.model == "KAN"]
    rows = []
    for ch in CHARS:
        for sp in SPACES:
            oof = R[sp]["OOF"][ch]
            psp = "raw" if sp == "standardised" else sp      # same networks on mould A
            per = P[(P.characteristic == ch) & (P.feature_space == psp)]
            lim_cal = float(per.coverage_mean.min())
            z = Z[(Z.characteristic == ch) & (Z.feature_space == sp) & (Z.model == "KAN") & (Z.variant == "full")]
            for r in z.itertuples():
                cA, l11 = coverage_limit_eq11(oof, int(r.n_shots))
                rows.append(dict(batch="target", characteristic=ch, feature_space=sp, mould=r.mould,
                                 period=np.nan, n_shots=int(r.n_shots), coverage=r.coverage, coverage_A=cA,
                                 limit_eq11=l11, flag_eq11=bool(r.coverage < l11),
                                 limit_calibrated=lim_cal, flag_calibrated=bool(r.coverage < lim_cal),
                                 cls=r.cls, rmse=r.rmse))
            if sp == "standardised":
                continue
            for q in per.itertuples():
                cA, l11 = coverage_limit_eq11(oof, int(q.n_shots))
                rows.append(dict(batch="period", characteristic=ch, feature_space=sp, mould="A",
                                 period=int(q.period), n_shots=int(q.n_shots), coverage=q.coverage_mean,
                                 coverage_A=cA, limit_eq11=l11, flag_eq11=bool(q.coverage_mean < l11),
                                 limit_calibrated=lim_cal, flag_calibrated=bool(q.coverage_mean < lim_cal),
                                 cls="", rmse=q.rmse_corrected))
    return pd.DataFrame(rows)


def gate_summary(G):
    """Flag counts of both coverage limits and the AUROC of batch coverage for
    class M against classes S and P."""
    t = G[G.batch == "target"]
    p = G[G.batch == "period"]
    out = []
    for sel, name in [(t, "all spaces"), (t[t.feature_space != "dimensionless"], "raw and standardised")]:
        m = sel.cls == "M"
        for lim in ("eq11", "calibrated"):
            f = sel[f"flag_{lim}"]
            pp = p if name == "all spaces" else p[p.feature_space == "raw"]
            out.append(dict(transfers=name, limit=lim, n_transfers=len(sel),
                            M_flagged=int((f & m).sum()), M_total=int(m.sum()),
                            SP_flagged=int((f & ~m).sum()), SP_total=int((~m).sum()),
                            periods_flagged=int(pp[f"flag_{lim}"].sum()), periods_total=len(pp),
                            auroc_low_coverage_for_M=auroc(-sel.coverage.values, m.values)))
    return pd.DataFrame(out)


def table_temporal(T):
    """Temporal summary plus the corrected RMSE range over the folds of each
    split (each fold with its own noise floor)."""
    S = T["Summary"].copy()
    P = T["Predictions"]
    lo, hi = [], []
    for r in S.itertuples():
        q = P[(P.characteristic == r.characteristic) & (P.feature_space == r.feature_space)]
        fcol, pcol = f"fold_{r.split}", f"pred_{r.model}_{r.split}"
        q = q[q[fcol].notna() & q[pcol].notna()] if fcol in q and pcol in q else q.iloc[:0]
        vals = []
        for _, g in q.groupby(fcol):
            y, p = g["y"].values, g[pcol].values
            st = C.shot_stats(y, y, g["shot"].values, g["cav"].values)
            sig = float(np.sqrt(st[:, 2].sum() / max(st[:, 3].sum(), 1)))
            vals.append(C.corrected_rmse(float(np.sqrt(np.mean((p - y) ** 2))), sig))
        lo.append(min(vals) if vals else np.nan)
        hi.append(max(vals) if vals else np.nan)
    S["fold_rmse_corrected_min"], S["fold_rmse_corrected_max"] = lo, hi
    return S


def table_distance(R, Z):
    S = cat(R, "Shift")
    z = Z[(Z.model == "KAN") & (Z.variant == "full")][["characteristic", "feature_space", "mould",
                                                         "rmse", "dr", "coverage"]]
    return S.merge(z, on=["characteristic", "feature_space", "mould"], how="left")


def lot_map(data_dir, mould, ch):
    df, _ = C.load_mould_data(data_dir, mould, ch)
    return df.groupby(df[C.SHOT_KEY].astype(str))["BatchNumberResin"].first().astype(str)


def decompose(y, p, cav, lot, shots):
    """Corrected RMSE as it stands and after removing, in turn, the mean error,
    the cavity mean errors and the resin-lot mean errors (Table 6)."""
    y = np.asarray(y, float)
    st = C.shot_stats(y, y, np.asarray(shots), np.asarray(cav))
    sig = float(np.sqrt(st[:, 2].sum() / max(st[:, 3].sum(), 1)))
    e = pd.Series(np.asarray(p, float) - y)
    rc = lambda v: C.corrected_rmse(float(np.sqrt(np.mean(v ** 2))), sig)
    out = [rc(e)]
    e = e - e.mean()
    out.append(rc(e))
    e = e - e.groupby(np.asarray(cav)).transform("mean")
    out.append(rc(e))
    e = e - e.groupby(np.asarray(lot)).transform("mean")
    out.append(rc(e))
    return out


def table_decomposition(R, data_dir):
    rows = []
    for ch in CHARS:
        sc = C.CHAR_META[ch]["scale"]
        lots = {m: lot_map(data_dir, m, ch) for m in C.MOULDS}
        for sp in ("raw", "standardised"):
            oof = R[sp]["OOF"][ch]
            P = R[sp]["Predictions"]
            for net in NETS:
                lotA = oof["__shot"].map(lots["A"]).fillna("na").values
                d = decompose(oof["__y"] * sc, oof[f"pred_{net}"] * sc, oof["__cav"], lotA, oof["__shot"])
                yc = oof["__y"] - oof.groupby("__cav")["__y"].transform("mean")
                rows.append(dict(characteristic=ch, feature_space=sp, model=net, mould="A",
                                 rmse=d[0], no_bias=d[1], no_cavity=d[2], no_lot=d[3],
                                 n_lots=int(pd.Series(lotA).nunique()),
                                 lot_share_response=_share(yc, lotA)))
                for m in C.TARGET_MOULDS:
                    q = P[(P.characteristic == ch) & (P.mould == m) & (P.model == net) & (P.variant == "full")]
                    lot = q["shot"].map(lots[m]).fillna("na").values
                    d = decompose(q["y"], q["pred"], q["cav"], lot, q["shot"])
                    yc = q["y"] - q.groupby("cav")["y"].transform("mean")
                    rows.append(dict(characteristic=ch, feature_space=sp, model=net, mould=m,
                                     rmse=d[0], no_bias=d[1], no_cavity=d[2], no_lot=d[3],
                                     n_lots=int(pd.Series(lot).nunique()),
                                     lot_share_response=_share(yc, lot)))
    return pd.DataFrame(rows)


def _share(v, g):
    v = pd.Series(np.asarray(v, float))
    w = v - v.groupby(np.asarray(g)).transform("mean")
    return float(1 - np.mean(w ** 2) / np.mean((v - v.mean()) ** 2))


def table_budget(F, T):
    """Label budgets (Table 8): the smallest n from which the median RMSE over
    the random draws stays within the limit at every larger budget."""
    Rn = F["Runs"]
    rnd = Rn[Rn.selection.isin(["random", "none"])].copy()
    rows = []
    keys = rnd[rnd.method != "zero-shot"].groupby(
        ["characteristic", "feature_space", "mould", "model", "method"]).size().index
    for ch, sp, md, net, meth in keys:
        g = rnd[(rnd.characteristic == ch) & (rnd.feature_space == sp) & (rnd.mould == md) &
                (rnd.model == net) & (rnd.method == meth)]
        z = rnd[(rnd.characteristic == ch) & (rnd.feature_space == sp) & (rnd.mould == md) &
                (rnd.model == net) & (rnd.method == "zero-shot")]
        g = pd.concat([z, g])
        med = g.groupby("n_shots").agg(rmse=("rmse_corrected", "median"), lim_s=("limit", "first"),
                                       n_eval=("n_eval_shots", "first")).reset_index()
        med["lim_p"] = [period_limit(T, ch, sp, net, ne)[1] for ne in med.n_eval]
        out = {}
        for k, col in (("source", "lim_s"), ("period", "lim_p")):
            ok = list(med.rmse <= med[col])
            ns = list(med.n_shots)
            b = np.nan
            for i in range(len(ns)):
                if all(ok[i:]):
                    b = ns[i]
                    break
            out[k] = b
        rows.append(dict(characteristic=ch, feature_space=sp, mould=md, model=net, method=meth,
                         budget_source=out["source"], budget_period=out["period"],
                         rmse_0=float(z.rmse_corrected.iloc[0]) if len(z) else np.nan,
                         rmse_5=float(med.loc[med.n_shots == 5, "rmse"].iloc[0]),
                         rmse_20=float(med.loc[med.n_shots == 20, "rmse"].iloc[0])))
    return pd.DataFrame(rows)


def table_selection(F):
    Rn = F["Runs"]
    Rn = Rn[Rn.n_shots > 0]
    rows = []
    for (net, meth), g in Rn.groupby(["model", "method"]):
        ratios = {"herding": [], "first": []}
        rhos = []
        for key, h in g.groupby(["characteristic", "feature_space", "mould", "n_shots"]):
            rnd = h[h.selection == "random"]
            med = rnd.rmse_corrected.median()
            for s in ratios:
                v = h[h.selection == s].rmse_corrected
                if len(v) and med > 0:
                    ratios[s].append(float(v.iloc[0]) / med)
            if rnd.rmse_corrected.std() > 0 and rnd.mmd2_selection.std() > 0:
                rhos.append(sp_stats.spearmanr(rnd.mmd2_selection, rnd.rmse_corrected)[0])
        rows.append(dict(model=net, method=meth, n_combinations=len(ratios["herding"]),
                         rho_mmd_median=float(np.median(rhos)), rho_positive=float(np.mean(np.array(rhos) > 0)),
                         herding_ratio=float(np.median(ratios["herding"])),
                         herding_beats=float(np.mean(np.array(ratios["herding"]) < 1)),
                         first_ratio=float(np.median(ratios["first"])),
                         first_beats=float(np.mean(np.array(ratios["first"]) < 1))))
    return pd.DataFrame(rows)


# =============================================================================
# FIGURES
# =============================================================================
def fig_workflow(out):
    """Fig. 1, study workflow."""
    W, H = 100.0, 50.0
    fig = plt.figure(figsize=(C.DOUBLE_COL_IN, C.DOUBLE_COL_IN * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    SRC, TGT = "#1f5fa8", "#c2410c"
    SRC_BG, TGT_BG = "#eef3fa", "#fdf1ea"
    LINE = "#8a8984"

    def lane(y, h, colour, bg, title):
        ax.add_patch(mpatches.FancyBboxPatch((0.6, y), W - 1.2, h,
                                             boxstyle="round,pad=0,rounding_size=1.6",
                                             fc=bg, ec="none", zorder=0))
        ax.add_patch(mpatches.FancyBboxPatch((0.6, y), 1.1, h,
                                             boxstyle="round,pad=0,rounding_size=0.5",
                                             fc=colour, ec="none", zorder=1))
        ax.text(3.0, y + h - 1.4, title, ha="left", va="top", fontsize=8.0,
                fontweight="bold", color=colour, zorder=3)

    def card(x, y, w, h, num, title, colour):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
                                             boxstyle="round,pad=0,rounding_size=1.2",
                                             fc="white", ec="#d9d8d3", lw=0.7, zorder=2))
        ax.add_patch(mpatches.Circle((x + 2.6, y + h - 2.6), 1.55, fc=colour, ec="none",
                                     zorder=3))
        ax.text(x + 2.6, y + h - 2.62, str(num), ha="center", va="center", fontsize=7.2,
                fontweight="bold", color="white", zorder=4)
        ax.text(x + 5.0, y + h - 2.6, title, ha="left", va="center", fontsize=7.6,
                fontweight="bold", color=INK, zorder=4)

    def chip(x, y, w, text, colour, filled=False, h=3.0, fs=6.6):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
                                             boxstyle="round,pad=0,rounding_size=1.4",
                                             fc=colour if filled else "white",
                                             ec=colour, lw=0.8, zorder=3))
        ax.text(x + w / 2, y + h / 2 - 0.05, text, ha="center", va="center", fontsize=fs,
                color="white" if filled else colour, fontweight="bold" if filled else "normal",
                zorder=4)

    def note(x, y, text, size=6.4):
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK2, zorder=4)

    def arrow(x0, y0, x1, y1, colour=LINE, style="-|>", ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=5,
                    arrowprops=dict(arrowstyle=style, color=colour, lw=1.1, ls=ls,
                                    shrinkA=0, shrinkB=0, mutation_scale=8))

    # lanes
    lane(27.0, 22.0, SRC, SRC_BG, "Source mould A")
    lane(1.0, 22.5, TGT, TGT_BG, "Target moulds B, C and D")

    # source lane cards
    cw, ch_, cy = 21.0, 15.5, 29.0
    xs = [3.0, 27.3, 51.6, 75.9]
    card(xs[0], cy, cw, ch_, 1, "Production data", SRC)
    chip(xs[0] + 1.5, cy + 7.2, 8.4, "Diameter", SRC)
    chip(xs[0] + 11.1, cy + 7.2, 8.4, "Viscosity", SRC)
    chip(xs[0] + 1.5, cy + 2.4, 8.4, "Tensile", SRC)
    chip(xs[0] + 11.1, cy + 2.4, 8.4, "4 cavities", SRC, filled=True)

    card(xs[1], cy, cw, ch_, 2, "Feature spaces", SRC)
    chip(xs[1] + 1.5, cy + 7.2, 6.0, "Raw", SRC)
    chip(xs[1] + 8.5, cy + 7.2, 11.0, "Dimensionless", SRC)
    chip(xs[1] + 4.5, cy + 2.4, 12.0, "Standardised", SRC)

    card(xs[2], cy, cw, ch_, 3, "Networks", SRC)
    chip(xs[2] + 1.5, cy + 7.2, 8.4, "KAN", SRC, filled=True)
    chip(xs[2] + 11.1, cy + 7.2, 8.4, "MLP", SRC, filled=True)
    note(xs[2] + cw / 2, cy + 3.9, "nested CV, five seeds")

    card(xs[3], cy, cw, ch_, 4, "Accuracy limits", SRC)
    chip(xs[3] + 1.0, cy + 7.2, 19.0, "Withheld shots", SRC)
    chip(xs[3] + 1.0, cy + 2.4, 19.0, "Withheld periods", SRC)

    for k in range(3):
        arrow(xs[k] + cw + 0.2, cy + ch_ / 2, xs[k + 1] - 0.2, cy + ch_ / 2)

    # frozen hand-over from the networks to the target lane
    fx = xs[2] + cw / 2
    ax.add_patch(mpatches.FancyBboxPatch((fx - 7.6, 23.9), 15.2, 2.7,
                                         boxstyle="round,pad=0,rounding_size=1.3",
                                         fc=INK2, ec="none", zorder=6))
    ax.text(fx, 25.22, "frozen ensembles", ha="center", va="center", fontsize=6.6,
            color="white", fontweight="bold", zorder=7)
    arrow(fx, cy - 0.2, fx, 26.7)

    # target lane cards
    ty, th = 3.0, 15.5
    tw = [27.5, 30.5, 29.4]
    tx = [3.0, 33.2, 66.4]
    card(tx[0], ty, tw[0], th, 5, "Zero-shot transfer", TGT)
    chip(tx[0] + 1.6, ty + 7.2, 11.6, "No target labels", TGT, fs=6.2)
    chip(tx[0] + 14.3, ty + 7.2, 11.6, "Source limit met", TGT, filled=True, fs=6.2)
    chip(tx[0] + 1.6, ty + 2.4, 11.6, "Period limit met", TGT, filled=True, fs=6.2)
    chip(tx[0] + 14.3, ty + 2.4, 11.6, "Both exceeded", TGT, filled=True, fs=6.2)

    card(tx[1], ty, tw[1], th, 6, "Diagnosis", TGT)
    chip(tx[1] + 1.3, ty + 7.2, 13.6, "Error decomposition", TGT, fs=6.2)
    chip(tx[1] + 15.6, ty + 7.2, 13.6, "MMD² distance", TGT, fs=6.2)
    chip(tx[1] + 8.45, ty + 2.4, 13.6, "KAN grid coverage", TGT, fs=6.2)

    card(tx[2], ty, tw[2], th, 7, "Few-shot adaptation", TGT)
    chip(tx[2] + 1.3, ty + 7.2, 13.0, "5, 10, 20 shots", TGT, fs=6.3)
    chip(tx[2] + 15.1, ty + 7.2, 13.0, "Offset, fine-tuning", TGT, fs=6.3)
    chip(tx[2] + 8.2, ty + 2.4, 13.0, "Label budget", TGT, filled=True)

    arrow(tx[0] + tw[0] + 0.2, ty + th / 2, tx[1] - 0.2, ty + th / 2)
    arrow(tx[1] + tw[1] + 0.2, ty + th / 2, tx[2] - 0.2, ty + th / 2)
    # frozen ensembles feed the zero-shot transfer
    zx = tx[0] + tw[0] - 4.0
    ax.plot([fx - 7.8, zx, zx], [25.25, 25.25, 21.0], color=LINE, lw=1.1, zorder=5)
    arrow(zx, 21.0, zx, ty + th + 0.2)
    # the references judge every transfer
    rx = xs[3] + cw / 2
    ax.plot([rx, rx], [cy - 0.2, 21.0], color=SRC, lw=1.0, ls=(0, (3, 2)), zorder=5)
    arrow(rx, 21.0, rx, ty + th + 0.2, colour=SRC, ls=(0, (3, 2)))
    ax.text(rx - 1.0, 21.0, "judge every transfer", ha="right", va="center", fontsize=6.2,
            color=SRC, style="italic", zorder=6)
    C.save_fig(fig, out, "Fig01_Workflow")


def load_raw_frames(data_dir):
    frames = {}
    C.set_feature_space("standardised")
    for ch in CHARS:
        frames[ch] = {}
        for m in C.MOULDS:
            df, _ = C.load_mould_data(data_dir, m, ch)
            fr, _ = C.engineer_features(df)
            fr, _ = C.preprocess_target(fr)
            frames[ch][m] = fr
    C.set_feature_space("raw")
    return frames


def fig_data_overview(frames, out):
    """Fig. 2, responses and cavity offsets of the four moulds."""
    fig, axes = plt.subplots(2, 3, figsize=(C.DOUBLE_COL_IN, 4.5),
                             gridspec_kw=dict(height_ratios=[1.25, 1.0]))
    for j, ch in enumerate(CHARS):
        meta = C.CHAR_META[ch]
        sc = meta["scale"]
        ax = axes[0, j]
        vs = 1.0 if ch == "MDK" else sc
        data = [frames[ch][m]["__y"].values * vs for m in C.MOULDS]
        parts = ax.violinplot(data, showmedians=True, widths=0.75)
        for b, m in zip(parts["bodies"], C.MOULDS):
            b.set_facecolor(MOULD_COLORS[m])
            b.set_edgecolor("0.3")
            b.set_alpha(0.55)
        for k in ("cbars", "cmins", "cmaxes", "cmedians"):
            parts[k].set_color("0.25")
            parts[k].set_linewidth(0.8)
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(C.MOULDS)
        ax.set_xlabel("Mould")
        ax.set_ylabel(f"{meta['label']} ({'mm' if ch == 'MDK' else meta['report_unit']})")
        if ch == "MDK":
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.set_title(f"({'abc'[j]}) {meta['label']}")
        style_axis(ax)
        ax = axes[1, j]
        x = np.arange(4)
        for k, m in enumerate(C.MOULDS):
            fr = frames[ch][m]
            gm = fr["__y"].mean()
            offs = [(fr.loc[fr["__cav"] == c, "__y"].mean() - gm) * sc for c in C.CAVITY_NUMBERS]
            ax.plot(x + (k - 1.5) * 0.07, offs, marker="o", color=MOULD_COLORS[m], ms=3.5, lw=1.1,
                    label=f"Mould {m}")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}" for c in C.CAVITY_NUMBERS])
        ax.set_xlabel("Cavity")
        ax.set_ylabel(f"Cavity offset ({meta['report_unit']})")
        ax.set_title(f"({'def'[j]}) Cavity offsets")
        style_axis(ax)
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.tight_layout(h_pad=1.0, w_pad=1.0, rect=(0, 0.05, 1, 1))
    C.save_fig(fig, out, "Fig02_DataOverview")


def fig_feature_spaces(frames, out):
    """Fig. 3, three gear-diameter inputs in the three feature spaces."""
    fr = frames["MDK"]
    rows = [("Raw", [("ActPrsInjectionMax", "Peak injection pressure (bar)"),
                     ("ActVolSwitchOver", "Switch-over volume (cm³)"),
                     ("ActFlwCoolingUnit6", "Flow of cooling unit 6 (L/min)")]),
            ("Dimensionless", [("Pi_pCavMax", "Own-cavity / injection pressure (-)"),
                               ("Pi_vSw", "Switch-over volume / dose (-)"),
                               ("Pi_q6", "Flow share of cooling unit 6 (-)")]),
            ("Standardised", [("ActPrsInjectionMax_std", "Peak injection pressure (IQR units)"),
                              ("ActVolSwitchOver_std", "Switch-over volume (IQR units)"),
                              ("ActFlwCoolingUnit6_std", "Flow of cooling unit 6 (IQR units)")])]
    fig, axes = plt.subplots(3, 3, figsize=(C.DOUBLE_COL_IN, 5.2))
    for i, (sp, cols) in enumerate(rows):
        for j, (f, name) in enumerate(cols):
            ax = axes[i, j]
            data = [fr[m][f].values for m in C.MOULDS]
            bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                            medianprops=dict(color=INK, lw=1.0))
            for patch, m in zip(bp["boxes"], C.MOULDS):
                patch.set_facecolor(MOULD_COLORS[m])
                patch.set_alpha(0.6)
            ax.set_xticks(range(1, 5))
            ax.set_xticklabels(C.MOULDS)
            ax.set_title(f"({'abcdefghi'[3 * i + j]}) {name}", fontsize=7.2)
            if sp == "Raw":
                # absolute values are confidential, so no y-axis values
                ax.set_yticks([])
                ax.grid(False)
                ax.spines["left"].set_visible(False)
            else:
                style_axis(ax)
        axes[i, 0].set_ylabel(sp, fontsize=8, fontweight="bold")
    fig.tight_layout(h_pad=1.1, w_pad=1.0)
    C.save_fig(fig, out, "Fig03_FeatureSpaces")


def fig_reference(T, Z, out):
    """Fig. 5, mould A references and zero-shot RMSE (raw space)."""
    S = T["Summary"]
    fig, axes = plt.subplots(1, 3, figsize=(C.DOUBLE_COL_IN, 2.6))
    cats = ["Shots", "Days", "Periods", "B", "C", "D"]
    for j, ch in enumerate(CHARS):
        ax = axes[j]
        for k, net in enumerate(NETS):
            s = S[(S.characteristic == ch) & (S.feature_space == "raw") & (S.model == net)].set_index("split")
            z = Z[(Z.characteristic == ch) & (Z.feature_space == "raw") & (Z.model == net)
                  & (Z.variant == "full")].set_index("mould")
            vals = [s.loc["shot", "rmse_corrected"], s.loc["day", "rmse_corrected"],
                    s.loc["period", "rmse_corrected"]] + \
                   [z.loc[m, "rmse"] for m in C.TARGET_MOULDS]
            x = np.arange(len(cats)) + (k - 0.5) * 0.22
            ax.plot(x, vals, ls="", marker=NET_MARKERS[net], ms=5, color=NET_COLORS[net],
                    mfc=NET_COLORS[net] if net == "KAN" else "white", mew=1.1, label=NET_LABEL[net])
        ax.axvspan(2.5, 5.5, color="#f4f3ef", zorder=0)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(["Shot", "Day", "Period", "B", "C", "D"], fontsize=6.3)
        ax.set_xlim(-0.5, 5.5)
        lo, hi = ax.get_ylim()
        ax.set_ylim(0, hi * 1.12)
        ax.text(1.0, hi * 1.06, "Mould A, withheld", ha="center", va="center", fontsize=6.6, color=INK2)
        ax.text(4.0, hi * 1.06, "Target moulds", ha="center", va="center", fontsize=6.6, color=INK2)
        ax.set_ylabel(f"Corrected RMSE ({unit(ch)})")
        ax.set_title(f"({'abc'[j]}) {label(ch)}")
        style_axis(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.08, 1, 1))
    C.save_fig(fig, out, "Fig05_Reference")


def fig_zero_shot(Z, out):
    """Fig. 6, zero-shot RMSE against both limits."""
    fig, axes = plt.subplots(3, 3, figsize=(C.DOUBLE_COL_IN, 6.4))
    spaces = ["raw", "dimensionless", "standardised"]
    for i, ch in enumerate(CHARS):
        for j, md in enumerate(C.TARGET_MOULDS):
            ax = axes[i, j]
            z = Z[(Z.characteristic == ch) & (Z.mould == md) & (Z.variant == "full")]
            for k, net in enumerate(NETS):
                for x, sp in enumerate(spaces):
                    q = z[(z.model == net) & (z.feature_space == sp)]
                    if not len(q):
                        continue
                    q = q.iloc[0]
                    xx = x + (k - 0.5) * 0.24
                    # every point is judged against the limits of its own network and space
                    ax.add_patch(mpatches.Rectangle((xx - 0.105, q.rmse_A), 0.21, q.limit_source - q.rmse_A,
                                                    fc=BAND, ec="none", zorder=0))
                    ax.plot([xx - 0.105, xx + 0.105], [q.limit_period] * 2, color=PERIOD_COLOR, lw=1.0,
                            ls=(0, (2.2, 1.2)), zorder=1)
                    ax.plot([xx, xx], [q.rmse_seed_min, q.rmse_seed_max], color=NET_COLORS[net],
                            lw=0.9, alpha=0.7, zorder=2) if np.isfinite(q.rmse_seed_min) else None
                    ax.plot(xx, q.rmse, marker=NET_MARKERS[net], ms=5, color=NET_COLORS[net],
                            mfc=NET_COLORS[net] if net == "KAN" else "white", mew=1.1, ls="", zorder=3)
            ax.set_xticks(range(3))
            ax.set_xticklabels(["Raw", "Dimless", "Std"], fontsize=6.8)
            ax.set_xlim(-0.5, 2.5)
            ax.set_yscale("log")
            vals = np.r_[z.rmse.values, z.rmse_seed_max.dropna().values, z.rmse_A.values, z.limit_period.values]
            vals = vals[np.isfinite(vals) & (vals > 0)]
            ax.set_ylim(0.8 * np.min(vals), 1.25 * np.max(vals))
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(mticker.FuncFormatter(
                lambda v, _: f"{v:g}" if str(f"{v:g}")[0] in "25" else ""))
            ax.tick_params(axis="y", which="minor", labelsize=6.2)
            style_axis(ax)
            ax.set_title(f"({'abcdefghi'[3 * i + j]}) {label(ch)}, mould {md}", fontsize=7.4)
            if j == 0:
                ax.set_ylabel(f"Corrected RMSE ({unit(ch)})")
    handles = [Line2D([], [], ls="", marker="o", ms=5, color=NET_COLORS["KAN"], label="KAN ensemble"),
               Line2D([], [], ls="", marker="s", ms=5, color=NET_COLORS["MLPN"], mfc="white", mew=1.1,
                      label="MLP ensemble"),
               Line2D([], [], color=INK2, lw=0.9, label="range of single seeds"),
               mpatches.Patch(facecolor=BAND, edgecolor="none",
                              label="source reference to source limit of that network and space"),
               Line2D([], [], color=PERIOD_COLOR, lw=1.0, ls=(0, (2.2, 1.2)),
                      label="period limit of that network and space")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=1.0, w_pad=1.0, rect=(0, 0.07, 1, 1))
    C.save_fig(fig, out, "Fig06_ZeroShot")


def fig_sweep(R, out):
    """Fig. 7, RMSE ratio under controlled input shifts."""
    fig, axes = plt.subplots(3, 3, figsize=(C.DOUBLE_COL_IN, 6.2))
    styles = {"B": "-", "C": "--", "D": ":"}
    for i, ch in enumerate(CHARS):
        for j, sp in enumerate(SPACES):
            ax = axes[i, j]
            sw = R[sp]["Sweep"]
            sw = sw[sw.characteristic == ch]
            for d, g in sw.groupby("direction"):
                g = g.sort_values("fraction")
                if d.startswith("random"):
                    ax.plot(g["mmd2"], g["dr"], color="#b8b7b2", lw=0.8, zorder=1)
                else:
                    m = d.split()[-1]
                    ax.plot(g["mmd2"], g["dr"], color=MOULD_COLORS[m], lw=1.5, ls=styles[m], zorder=2)
            ob = R[sp]["SweepObserved"]
            ob = ob[ob.characteristic == ch]
            for r in ob.itertuples():
                ax.plot(r.mmd2_fold_models, r.dr_fold_models, marker="*", ms=10,
                        mfc=MOULD_COLORS[r.mould], mec=INK, mew=0.5, ls="", zorder=4)
            th = R[sp]["DistanceThesis"]
            th = th[th.characteristic == ch].iloc[0]
            ax.text(0.03, 0.97, f"ρ = {th.sweep_rho:.2f}", transform=ax.transAxes, ha="left", va="top",
                    fontsize=6.8, color=INK)
            ax.axhline(1.0, color=INK2, ls=":", lw=0.7)
            ax.set_xlim(left=0)
            headroom(ax)
            style_axis(ax)
            ax.set_title(f"({'abcdefghi'[3 * i + j]}) {label(ch)}, {SPACE_LABEL[sp].lower()}", fontsize=7.4)
            if j == 0:
                ax.set_ylabel("Corrected RMSE ratio to mould A")
            if i == 2:
                ax.set_xlabel("MMD² to mould A")
    handles = [Line2D([], [], color=MOULD_COLORS[m], lw=1.5, ls=styles[m], label=f"towards mould {m}")
               for m in C.TARGET_MOULDS] + [
        Line2D([], [], color="#b8b7b2", lw=0.8, label="random directions"),
        Line2D([], [], ls="", marker="*", ms=9, mfc="white", mec=INK, label="observed target mould")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=1.0, w_pad=0.9, rect=(0, 0.05, 1, 1))
    C.save_fig(fig, out, "Fig07_ShiftSweep")


def fig_coverage(R, out):
    """Fig. 8, KAN grid coverage of mould A and the targets."""
    fig, axes = plt.subplots(3, 3, figsize=(C.DOUBLE_COL_IN, 5.8))
    for i, ch in enumerate(CHARS):
        for j, sp in enumerate(SPACES):
            ax = axes[i, j]
            P = R[sp]["Predictions"]
            P = P[(P.characteristic == ch) & (P.model == "KAN") & (P.variant == "full")]
            data = [R[sp]["OOF"][ch]["kan_coverage"].dropna().values] + \
                   [P.loc[P.mould == m, "coverage"].values for m in C.TARGET_MOULDS]
            bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                            medianprops=dict(color=INK, lw=1.0))
            for patch, m in zip(bp["boxes"], C.MOULDS):
                patch.set_facecolor(MOULD_COLORS[m])
                patch.set_alpha(0.6)
            for k, d in enumerate(data):
                ax.text(k + 1, 1.05, f"{np.mean(d):.2f}", ha="center", va="bottom", fontsize=6.4, color=INK)
            ax.set_ylim(0, 1.17)
            ax.set_xticks(range(1, 5))
            ax.set_xticklabels(["A"] + list(C.TARGET_MOULDS))
            style_axis(ax)
            ax.set_title(f"({'abcdefghi'[3 * i + j]}) {label(ch)}, {SPACE_LABEL[sp].lower()}",
                         fontsize=7.4, pad=9)
            if j == 0:
                ax.set_ylabel("KAN grid coverage")
    fig.tight_layout(h_pad=1.1, w_pad=0.9)
    C.save_fig(fig, out, "Fig08_Coverage")


def fig_fewshot(F, T, out, space="raw"):
    """Fig. 9, few-shot learning curves."""
    S = F["Summary"]
    fig, axes = plt.subplots(3, 3, figsize=(C.DOUBLE_COL_IN, 6.6))
    styles = {("KAN", "offset"): dict(color=NET_COLORS["KAN"], ls="-", marker="o", mfc=NET_COLORS["KAN"]),
              ("KAN", "fine-tune"): dict(color=NET_COLORS["KAN"], ls="--", marker="o", mfc="white"),
              ("MLPN", "offset"): dict(color=NET_COLORS["MLPN"], ls="-", marker="s", mfc=NET_COLORS["MLPN"]),
              ("MLPN", "fine-tune"): dict(color=NET_COLORS["MLPN"], ls="--", marker="s", mfc="white")}
    for i, ch in enumerate(CHARS):
        for j, md in enumerate(C.TARGET_MOULDS):
            ax = axes[i, j]
            s = S[(S.characteristic == ch) & (S.mould == md) & (S.feature_space == space)]
            nT = int(F["Gate"][(F["Gate"].characteristic == ch) & (F["Gate"].mould == md)].n_shots.iloc[0])
            lp_all = []
            # every network is judged against its own source and period limits
            for net in NETS:
                ref = s[(s.model == net) & (s.method.isin(["zero-shot", "offset"]))]
                ref = ref.groupby("n_shots").first().reset_index()
                lp = [period_limit(T, ch, space, net, nT - n)[1] for n in ref.n_shots]
                lp_all += lp
                if net == "KAN":
                    ax.fill_between(ref.n_shots, ref.rmse_A_corrected, ref.limit, color=BAND, lw=0, zorder=0)
                else:
                    ax.plot(ref.n_shots, ref.limit, color=NET_COLORS[net], lw=0.8, ls=(0, (1, 1.2)), zorder=1)
                ax.plot(ref.n_shots, lp, color=PERIOD_COLOR if net == "KAN" else NET_COLORS[net],
                        lw=1.0 if net == "KAN" else 0.8, ls=(0, (5, 1.5, 1, 1.5)), zorder=1)
            lp = lp_all
            for k, ((net, meth), st) in enumerate(styles.items()):
                g = s[(s.model == net) & (s.method == meth)]
                g = pd.concat([s[(s.model == net) & (s.method == "zero-shot")], g])
                g = g.sort_values("n_shots")
                dx = (k - 1.5) * 0.28
                ax.errorbar(g.n_shots + dx, g.rmsec_med, yerr=[g.rmsec_med - g.rmsec_q1, g.rmsec_q3 - g.rmsec_med],
                            color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"], ms=3.8,
                            lw=1.1, elinewidth=0.7, capsize=0, zorder=3)
            ax.set_xticks([0, 5, 10, 20])
            body = s[(s.n_shots > 0) | (s.model == "KAN")]
            cap = 1.25 * max(body.rmsec_q3.max(), max(lp))
            z0 = s[(s.model == "MLPN") & (s.method == "zero-shot")]
            if len(z0) and z0.rmsec_med.iloc[0] > cap:
                ax.plot(0.28, cap * 0.965, marker="^", ms=5, color=NET_COLORS["MLPN"], ls="", clip_on=False,
                        zorder=5)
                ax.text(20.8, cap * 0.965, f"MLP at 0 shots: {z0.rmsec_med.iloc[0]:.0f} {unit(ch)}",
                        fontsize=6.3, color=NET_COLORS["MLPN"], va="center", ha="right",
                        bbox=dict(fc="white", ec="none", pad=0.6))
            ax.set_ylim(0, cap)
            style_axis(ax)
            ax.set_title(f"({'abcdefghi'[3 * i + j]}) {label(ch)}, mould {md}", fontsize=7.4)
            if i == 2:
                ax.set_xlabel("Labelled target shots")
            if j == 0:
                ax.set_ylabel(f"Corrected RMSE ({unit(ch)})")
    handles = [Line2D([], [], color=NET_COLORS["KAN"], ls="-", marker="o", ms=4, label="KAN, offset"),
               Line2D([], [], color=NET_COLORS["KAN"], ls="--", marker="o", mfc="white", ms=4,
                      label="KAN, fine-tuning"),
               Line2D([], [], color=NET_COLORS["MLPN"], ls="-", marker="s", ms=4, label="MLP, offset"),
               Line2D([], [], color=NET_COLORS["MLPN"], ls="--", marker="s", mfc="white", ms=4,
                      label="MLP, fine-tuning"),
               mpatches.Patch(facecolor=BAND, edgecolor="none", label="KAN: source reference to source limit"),
               Line2D([], [], color=PERIOD_COLOR, lw=1.0, ls=(0, (5, 1.5, 1, 1.5)), label="KAN: period limit"),
               Line2D([], [], color=NET_COLORS["MLPN"], lw=0.8, ls=(0, (1, 1.2)), label="MLP: source limit"),
               Line2D([], [], color=NET_COLORS["MLPN"], lw=0.8, ls=(0, (5, 1.5, 1, 1.5)), label="MLP: period limit")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=1.0, w_pad=1.0, rect=(0, 0.075, 1, 1))
    C.save_fig(fig, out, "Fig09_FewShot")


def fig_procedure(out):
    """Fig. 10, commissioning procedure (Section 4.7)."""
    W, H = 100.0, 42.0
    fig = plt.figure(figsize=(C.DOUBLE_COL_IN, C.DOUBLE_COL_IN * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    SRC, TGT, OK, MID, BAD = "#1f5fa8", "#c2410c", "#1b7a4a", "#b7791f", "#b3261e"
    LINE = "#8a8984"

    def card(x, y, w, h, num, title, subtitle, colour):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                             fc="white", ec="#d9d8d3", lw=0.7, zorder=2))
        ax.add_patch(mpatches.FancyBboxPatch((x, y + h - 0.9), w, 0.9, boxstyle="round,pad=0,rounding_size=0.4",
                                             fc=colour, ec="none", zorder=3))
        ax.add_patch(mpatches.Circle((x + 3.0, y + h - 4.0), 1.7, fc=colour, ec="none", zorder=3))
        ax.text(x + 3.0, y + h - 4.02, str(num), ha="center", va="center", fontsize=7.6,
                fontweight="bold", color="white", zorder=4)
        ax.text(x + 5.6, y + h - 3.2, title, ha="left", va="center", fontsize=7.6,
                fontweight="bold", color=INK, zorder=4)
        ax.text(x + 5.6, y + h - 5.4, subtitle, ha="left", va="center", fontsize=6.4,
                color=INK2, style="italic", zorder=4)

    def line(x, y, text, colour=INK, size=6.6, bold=False):
        ax.text(x, y, text, ha="left", va="center", fontsize=size, color=colour,
                fontweight="bold" if bold else "normal", zorder=4)

    def chip(x, y, w, text, colour, filled=False, h=3.0, fs=6.4):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4",
                                             fc=colour if filled else "white", ec=colour, lw=0.8, zorder=3))
        ax.text(x + w / 2, y + h / 2 - 0.05, text, ha="center", va="center", fontsize=fs,
                color="white" if filled else colour, fontweight="bold" if filled else "normal", zorder=4)

    def arrow(x0, y0, x1, y1, colour=LINE):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.1, shrinkA=0, shrinkB=0,
                                    mutation_scale=8))

    cy, chh, cw = 15.0, 25.5, 30.0
    xs = [1.5, 35.0, 68.5]
    card(xs[0], cy, cw, chh, 1, "Temporal check", "source mould A, no new data", SRC)
    line(xs[0] + 2.0, cy + 15.6, "Re-evaluate the frozen model on")
    line(xs[0] + 2.0, cy + 13.0, "withheld production periods")
    chip(xs[0] + 2.0, cy + 7.3, cw - 4.0, "source limit, Eq. (6)", SRC)
    chip(xs[0] + 2.0, cy + 2.6, cw - 4.0, "period limit", SRC, filled=True)

    card(xs[1], cy, cw, chh, 2, "Unlabelled batch", "new mould, no labels", TGT)
    line(xs[1] + 2.0, cy + 15.6, "KAN grid coverage and MMD\u00b2:")
    line(xs[1] + 2.0, cy + 13.0, "do the inputs leave the trained region?")
    chip(xs[1] + 2.0, cy + 7.3, cw - 4.0, "novelty indicator, not a pass/fail gate", TGT, fs=6.1)
    chip(xs[1] + 2.0, cy + 2.6, cw - 4.0, "prefer a KAN, clip MLP inputs", TGT, filled=True, fs=6.3)

    card(xs[2], cy, cw, chh, 3, "Five labelled shots", "spread over the production run", TGT)
    line(xs[2] + 2.0, cy + 15.6, "Offset from the labelled shots,")
    line(xs[2] + 2.0, cy + 13.0, "fine-tuning for gear diameter")
    chip(xs[2] + 2.0, cy + 7.3, cw - 4.0, "judge against both limits", TGT, fs=6.3)
    chip(xs[2] + 2.0, cy + 2.6, cw - 4.0, "more shots only where needed", TGT, filled=True, fs=6.3)

    arrow(xs[0] + cw + 0.3, cy + chh / 2, xs[1] - 0.3, cy + chh / 2)
    arrow(xs[1] + cw + 0.3, cy + chh / 2, xs[2] - 0.3, cy + chh / 2)
    # the limits of step 1 judge the result of step 3
    xj = xs[2] + 8.0
    ax.plot([xs[0] + cw / 2, xs[0] + cw / 2, xj], [cy - 0.3, 12.2, 12.2], color=SRC, lw=1.0,
            ls=(0, (3, 2)), zorder=5)
    arrow(xj, 12.2, xj, cy - 0.3, colour=SRC)
    ax.text((xs[0] + cw / 2 + xj) / 2, 12.9, "limits of step 1 judge every transfer", ha="center",
            va="bottom", fontsize=6.3, color=SRC, style="italic", zorder=6)
    # outcomes of step 3
    ow, oy, oh = 31.0, 1.2, 4.2
    ox = [1.5, 34.5, 67.5]
    xo = xs[2] + cw - 6.0
    ax.plot([xo, xo], [cy - 0.3, 8.6], color=LINE, lw=1.0, zorder=4)
    ax.plot([ox[0] + ow / 2, xo], [8.6, 8.6], color=LINE, lw=1.0, zorder=4)
    for x in ox:
        arrow(x + ow / 2, 8.6, x + ow / 2, oy + oh + 0.2)
    ax.text(xo - 1.0, 9.4, "outcome of step 3", ha="right", va="bottom", fontsize=6.3, color=INK2,
            style="italic", zorder=6)
    chip(ox[0], oy, ow, "S: within the source limit, deploy", OK, filled=True, h=oh, fs=6.6)
    chip(ox[1], oy, ow, "P: within the period limit, deploy", MID, filled=True, h=oh, fs=6.6)
    chip(ox[2], oy, ow, "M: more labels or better signals", BAD, filled=True, h=oh, fs=6.6)
    C.save_fig(fig, out, "Fig10_Procedure")


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Manuscript tables and figures")
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args()
    out = os.path.join(a.results_root, "Comparison")
    os.makedirs(out, exist_ok=True)
    R, T, F = load_all(a.results_root)
    Z = table_zero_shot(R, T)
    if not a.figures_only:
        tabs = dict(Table1_Data=table_data(R), Table3_Source=table_source(R),
                    Table4_Temporal=table_temporal(T), Table5_ZeroShot=Z,
                    Table6_Decomposition=table_decomposition(R, a.data_dir),
                    Table7_Distance=table_distance(R, Z),
                    Table8_Budget=table_budget(F, T), ShotSelection=table_selection(F),
                    Thesis=cat(R, "DistanceThesis"), Trust=cat(R, "Trust"), Gate=F["Gate"],
                    GateCalibration=table_gate(R, T, Z),
                    Periods=T["Periods"], Lots=T["Lots"], TemporalFewShot=T["FewShot"])
        tabs["GateSummary"] = gate_summary(tabs["GateCalibration"])
        for k, df in tabs.items():
            df.to_csv(os.path.join(out, f"{k}.csv"), index=False)
    fig_workflow(out)
    frames = load_raw_frames(a.data_dir)
    fig_data_overview(frames, out)
    fig_feature_spaces(frames, out)
    fig_reference(T, Z, out)
    fig_zero_shot(Z, out)
    fig_sweep(R, out)
    fig_coverage(R, out)
    fig_fewshot(F, T, out)
    fig_procedure(out)


if __name__ == "__main__":
    main()
