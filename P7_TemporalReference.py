#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 4: temporal reference of the source mould A.

The deployment configuration of mould A (its features and network sizes) is
refitted and scored on three splits of the same parts:
  shot    shot-grouped four-fold CV
  day     day-grouped four-fold CV
  period  four consecutive production periods, each withheld once
For each withheld period the stage also stores coverage, MMD^2 and an offset
calibration from 5, 10 and 20 labelled shots. The three-sigma period limit is
tabulated for target batches of 5 to 500 shots.

Outputs in <out>/P7_Results/Temporal/: Temporal_Predictions, _Summary,
_Periods, _FewShot, _Limits and _Lots (variance shares between resin lots,
orders, days and periods).

  python P7_TemporalReference.py --data-dir <folder> --out <folder> [--merge]
"""
import os, sys, json, argparse, time, zlib
import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import p7_common as C

torch.set_num_threads(1)
SPLITS = ["shot", "day", "period"]
N_PERIODS = 4
BUDGETS = [5, 10, 20]
MEAS_TIME_COL = "Date / Time"        # time stamp of the quality measurement


def production_day(frame, data_dir, ch):
    """Production day of every part. Falls back to the time stamp of the
    quality measurement when the process time stamp is missing for more than
    20 % of the parts or covers fewer than five days."""
    t = pd.to_datetime(frame["__time"], errors="coerce")
    if t.isna().mean() > 0.20 or t.dt.normalize().nunique() < 5:
        raw, _ = C.load_mould_data(data_dir, "A", ch)
        m = pd.to_datetime(raw[MEAS_TIME_COL], format="%d.%m.%y %H:%M:%S", errors="coerce")
        first = pd.Series(m.values, index=raw[C.SHOT_KEY].astype(str)).groupby(level=0).min()
        t = frame["__shot"].map(first)
        source = "measurement time stamp"
    else:
        source = "process time stamp"
    return t, source


def make_folds(frame, kind):
    idx = np.arange(len(frame))
    if kind == "shot":
        return [(tr, te) for _, _, tr, te in C.grouped_splits(frame["__shot"].values, 4)]
    if kind == "day":
        return [(tr, te) for _, _, tr, te in C.grouped_splits(frame["day"].values, 4)]
    days = np.array(sorted(frame["day"].unique()))
    cum = frame.groupby("day").size().reindex(days).cumsum().values
    cut = np.searchsorted(cum, np.linspace(0, cum[-1], N_PERIODS + 1)[1:-1])
    out = []
    for b in np.split(days, cut + 1):
        te = frame["day"].isin(b).values
        out.append((idx[~te], idx[te]))
    return out


def centred_r(y, p, groups):
    g = pd.DataFrame({"y": y, "p": p, "g": groups})
    yc = g.y - g.groupby("g").y.transform("mean")
    pc = g.p - g.groupby("g").p.transform("mean")
    if yc.std() == 0 or pc.std() == 0:
        return np.nan
    return float(np.corrcoef(yc, pc)[0, 1])


def run(ch, space, data_dir, out_root, draws, fewshot, logger):
    C.set_feature_space(space)
    mdir = os.path.join(out_root, "P7_Results", space, "Models", ch)
    metas = {m: json.load(open(os.path.join(mdir, f"{ch}_{m}_meta.json"))) for m in C.NETWORKS}
    meta = metas["KAN"]
    scale = meta["scale"]
    sig = meta["noise_floor_A"]["sigma_noise"] * scale
    fr = pd.read_csv(os.path.join(mdir, f"{ch}_MouldA_clean.csv"), dtype={"__shot": str})
    t, source = production_day(fr, data_dir, ch)
    fr = fr[t.notna().values].reset_index(drop=True)
    fr["day"] = t[t.notna().values].dt.strftime("%Y-%m-%d").values
    X, _ = C.design_matrix(fr, meta["features"])
    y = fr["__y"].values * scale
    cav, shots = fr["__cav"].values, fr["__shot"].values
    params = {}
    for m, mt in metas.items():
        params[m] = dict(mt["params"])
        params[m]["hidden_dims"] = tuple(params[m]["hidden_dims"])
    nc = len(meta["features"])
    shift = os.path.join(out_root, "P7_Results", space, "CrossMould", "CrossMould_Shift.csv")
    gamma_cm = None
    if os.path.exists(shift):
        g = pd.read_csv(shift); g = g[g.characteristic == ch]
        gamma_cm = float(g["gamma"].iloc[0]) if len(g) else None
    logger.info(f"{space} {ch}: {len(fr)} parts, {fr['day'].nunique()} days ({source})")
    splits = SPLITS if space == "raw" else ["shot", "period"]
    P = pd.DataFrame({"characteristic": ch, "feature_space": space, "shot": shots, "cav": cav,
                      "day": fr["day"].values, "y": y})
    summ, periods, runs, lim = [], [], [], []
    for model in C.NETWORKS:
        for kind in splits:
            pred = np.full(len(fr), np.nan); fold = np.zeros(len(fr), int)
            cov = np.full(len(fr), np.nan)
            for f, (tr, te) in enumerate(make_folds(fr, kind)):
                est = C.fit_ensemble(model, params[model], X[tr], y[tr], shots[tr])
                pred[te] = est.predict(X[te]); fold[te] = f
                if model == "KAN":
                    prof = C.kan_grid_profile(est, X[tr], nc)
                    cov[te], _ = C.kan_grid_coverage(est, X[te], prof)
                if kind != "period":
                    continue
                e = pred[te] - y[te]
                r = float(np.sqrt(np.mean(e ** 2)))
                yb, pb, cb, sb = y[te], pred[te], cav[te], shots[te]
                row = dict(characteristic=ch, feature_space=space, model=model, period=f + 1,
                           first_day=fr["day"].values[te].min(), last_day=fr["day"].values[te].max(),
                           n_parts=int(len(te)), n_shots=int(len(np.unique(sb))),
                           rmse=r, rmse_corrected=C.corrected_rmse(r, sig), bias=float(e.mean()),
                           r_cavity_centred=centred_r(yb, pb, cb))
                if model == "KAN":
                    scaler, _ = C.unwrap_pipeline(est)
                    Ztr, Zte = scaler.transform(X[tr])[:, :nc], scaler.transform(X[te])[:, :nc]
                    gamma = gamma_cm if gamma_cm else C.choose_gamma(Ztr, [Zte])[0]
                    mmd, _ = C.mmd2(Ztr, Zte, gamma)
                    row.update(coverage_mean=float(cov[te].mean()), mmd2=float(mmd), gamma=float(gamma))
                periods.append(row)
                logger.info(f"   {model} period {f + 1}: RMSE {r:.3f}  bias {e.mean():+.3f}")
                runs.append(dict(characteristic=ch, feature_space=space, model=model, period=f + 1,
                                 n_shots=0, method="zero-shot", draw=0, rmse=r,
                                 rmse_corrected=C.corrected_rmse(r, sig)))
                if not fewshot:
                    continue
                us = np.unique(sb)
                for n in BUDGETS:
                    rng = np.random.RandomState(zlib.crc32(f"{space}{ch}{f}{n}".encode()) % 2 ** 31)
                    for d in range(draws):
                        L = np.isin(sb, rng.choice(us, n, replace=False)); E = ~L
                        v = pb[E] + np.mean(yb[L] - pb[L])
                        rr = float(np.sqrt(np.mean((v - yb[E]) ** 2)))
                        runs.append(dict(characteristic=ch, feature_space=space, model=model,
                                         period=f + 1, n_shots=n, method="offset", draw=d, rmse=rr,
                                         rmse_corrected=C.corrected_rmse(rr, sig)))
            e = pred - y
            r = float(np.sqrt(np.mean(e ** 2)))
            nf = len(np.unique(fold))
            fr_rmse = [float(np.sqrt(np.mean(e[fold == i] ** 2))) for i in range(nf)]
            fr_bias = [float(e[fold == i].mean()) for i in range(nf)]
            day_m = pd.DataFrame({"d": fr["day"].values, "y": y, "p": pred, "c": cav})
            day_m["yc"] = day_m.y - day_m.groupby("c").y.transform("mean")
            day_m["pc"] = day_m.p - day_m.groupby("c").p.transform("mean")
            dm = day_m.groupby("d")[["yc", "pc"]].mean()
            yw = day_m.yc - day_m.groupby("d").yc.transform("mean")
            pw = day_m.pc - day_m.groupby("d").pc.transform("mean")
            summ.append(dict(characteristic=ch, feature_space=space, model=model, split=kind,
                             n_parts=int(len(fr)), n_shots=int(len(np.unique(shots))),
                             n_days=int(fr["day"].nunique()), day_source=source, sigma_noise=sig,
                             rmse=r, rmse_corrected=C.corrected_rmse(r, sig),
                             sd_response=float(np.std(y, ddof=1)),
                             fold_rmse_min=min(fr_rmse), fold_rmse_max=max(fr_rmse),
                             fold_bias_min=min(fr_bias), fold_bias_max=max(fr_bias),
                             r_cavity_centred=centred_r(y, pred, cav),
                             share_between_days=float(1 - np.mean(yw ** 2) / np.mean(day_m.yc ** 2)),
                             r_between_days=float(np.corrcoef(dm.yc, dm.pc)[0, 1]),
                             r_within_day=float(np.corrcoef(yw, pw)[0, 1]) if yw.std() > 0 else np.nan,
                             coverage_mean=float(np.nanmean(cov)) if model == "KAN" else np.nan))
            P[f"pred_{model}_{kind}"] = pred; P[f"fold_{kind}"] = fold
            if model == "KAN":
                P[f"coverage_{kind}"] = cov
            logger.info(f"   {model} {kind:6s} RMSE {r:.3f}  RMSE* {C.corrected_rmse(r, sig):.3f}")
        # period limit for target batches of 5 to 500 shots
        stats = C.shot_stats(y, P[f"pred_{model}_period"].values, shots, cav)
        for n in range(5, 501, 5):
            tl = C.transfer_limit(stats, n)
            lim.append(dict(characteristic=ch, feature_space=space, model=model, n_target_shots=n,
                            rmse_A_period=tl["rmse_A"], rmse_A_period_corrected=tl["rmse_A_corrected"],
                            limit_period=tl["limit_corrected"], limit_period_observed=tl["limit_observed"]))
    return P, pd.DataFrame(summ), pd.DataFrame(periods), pd.DataFrame(runs), pd.DataFrame(lim)


def lot_shares(out, data_dir):
    """Share of the variance of the cavity-centred response and of the mould A
    errors that lies between resin lots, orders, days and periods."""
    P = pd.read_csv(os.path.join(out, "Temporal_Predictions.csv"), dtype={"shot": str})
    P = P[P.feature_space == "raw"]
    rows = []
    for ch, d in P.groupby("characteristic"):
        raw, _ = C.load_mould_data(data_dir, "A", ch)
        raw = raw.drop_duplicates(C.SHOT_KEY)
        raw.index = raw[C.SHOT_KEY].astype(str)
        d = d.copy()
        d["resin lot"] = d["shot"].map(raw["BatchNumberResin"]).astype(str)
        d["order"] = d["shot"].map(raw["OrderNumber"]).astype(str)
        d["period"] = d["fold_period"]
        d["yc"] = d.y - d.groupby("cav").y.transform("mean")
        d["e_period"] = d.pred_KAN_period - d.y
        d["e_shot"] = d.pred_KAN_shot - d.y
        for col in ["resin lot", "order", "day", "period"]:
            g = d.groupby(col)

            def share(v):
                return float(1 - ((d[v] - g[v].transform("mean")) ** 2).mean()
                             / ((d[v] - d[v].mean()) ** 2).mean())
            rows.append(dict(characteristic=ch, grouping=col, n_groups=int(g.ngroups),
                             share_response=share("yc"), share_error_period=share("e_period"),
                             share_error_shot=share("e_shot")))
    pd.DataFrame(rows).to_csv(os.path.join(out, "Temporal_Lots.csv"), index=False)


NAMES = ["Temporal_Predictions", "Temporal_Summary", "Temporal_Periods", "Temporal_FewShot",
         "Temporal_Limits"]


def main():
    ap = argparse.ArgumentParser(description="Temporal reference of mould A")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chars", nargs="+", default=C.CHARACTERISTICS)
    ap.add_argument("--spaces", nargs="+", default=["raw", "dimensionless"])
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--no-fewshot", action="store_true")
    ap.add_argument("--merge", action="store_true", help="only merge the per-case files")
    a = ap.parse_args()
    out = os.path.join(a.out, "P7_Results", "Temporal"); os.makedirs(out, exist_ok=True)
    if not a.merge:
        for sp in a.spaces:
            for ch in a.chars:
                tag = f"{sp}_{ch}"
                logger = C.get_logger(f"P7_Temporal_{tag}", os.path.join(out, f"P7_Temporal_{tag}.log"))
                t0 = time.time()
                res = run(ch, sp, a.data_dir, a.out, a.draws, (not a.no_fewshot) and sp == "raw", logger)
                for nm, df in zip(NAMES, res):
                    df.to_csv(os.path.join(out, f"{nm}_{tag}.csv"), index=False)
                logger.info(f"{tag} finished in {(time.time() - t0) / 60:.1f} min")
    for nm in NAMES:
        parts = [pd.read_csv(os.path.join(out, f)) for f in sorted(os.listdir(out))
                 if f.startswith(nm + "_") and f.endswith(".csv")]
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(os.path.join(out, f"{nm}.csv"), index=False)
    lot_shares(out, a.data_dir)


if __name__ == "__main__":
    main()
