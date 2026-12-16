"""
Stage 2: zero-shot test of the frozen mould A ensembles on moulds B, C and D.

No retraining and no target labels go into the predictions. For every
characteristic and feature space the stage writes
  - RMSE, noise floor, noise-corrected RMSE and the source limit
    RMSE_A + 3 s_A(n_T) of every transfer (the period limit is added later
    by the comparison stage),
  - the same with inputs clipped to the mould A range,
  - MMD^2 and the mean feature shift between mould A and each target,
  - a controlled shift sweep on held-out mould A parts and shot blocks of
    about 20 shots on the targets,
  - KAN grid coverage and a kNN distance as novelty scores.
In the standardised space the targets are scored twice: with statistics from
the whole batch and from its first 10 shots.

  python P7_Test_CrossMould.py --feature-space raw --data-dir <folder> --results-root <folder>
"""
import os
import sys
import glob
import time
import pickle
import argparse
import traceback

import numpy as np
import pandas as pd
import joblib
from scipy import stats as sp_stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import p7_common as C                                                # noqa: E402

DATA_DIR = os.path.join(SCRIPT_DIR, "data")
RESULTS_ROOT = os.path.join(SCRIPT_DIR, "P7_Results")

N_BOOT = 2000
FIRST_SHOTS = 10
LARGE_ERROR_FACTOR = 2.0        # a large error is |e| > 2 x RMSE of mould A
MMD_PERMUTATIONS = 200
BLOCK_SHOTS = 20                # shots per block
MIN_BLOCK_SHOTS = 6
MIN_TOTAL_BLOCKS = 8
NOISE_MIN_SHOTS = 30            # noise floor flagged as uncertain below this
NOISE_MAX_REL_HALFWIDTH = 0.25  # ... or when its 95 % interval exceeds +-25 %
SWEEP_FRACTIONS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
SWEEP_RANDOM_DIRECTIONS = 5
SWEEP_MIN_NORM = 3.0            # smallest sweep range, in mould A SD units
SWEEP_OVERSHOOT = 1.25          # sweep range relative to the largest observed shift


# =============================================================================
# LOADING
# =============================================================================
def load_source(space_dir, char, model="KAN"):
    bundle = joblib.load(os.path.join(space_dir, "Models", char, f"{char}_{model}_bundle.joblib"))
    A = pd.read_csv(os.path.join(space_dir, "Models", char, f"{char}_MouldA_clean.csv"))
    A["__shot"] = A["__shot"].astype(str)
    oof = pd.read_csv(os.path.join(space_dir, "MouldA", char, f"{char}_OOF_Predictions.csv"))
    oof["__shot"] = oof["__shot"].astype(str)
    folds = []
    for p in sorted(glob.glob(os.path.join(space_dir, "MouldA", char, "checkpoints",
                                           "outer_*_ens.pkl"))):
        with open(p, "rb") as fh:
            folds.append(pickle.load(fh))
    return bundle, A, oof, folds


def load_target(data_dir, mould, char, logger):
    """Target frame in the active feature space, screened like mould A. In the
    standardised space a second frame uses statistics of the first 10 shots."""
    df, _ = C.load_mould_data(data_dir, mould, char)
    eng, n_missing = C.engineer_features(df)
    if n_missing:
        logger.info(f"    mould {mould}: {n_missing} parts dropped for missing process values")
    variants = {"full": eng}
    if C.FEATURE_SPACE == "standardised":
        first, _ = C.standardise_frame(eng, C.first_shots_mask(eng, FIRST_SHOTS))
        variants["first10"] = first
    out, prep = {}, None
    for k, fr in variants.items():
        out[k], p = C.preprocess_target(fr, logger if k == "full" else None, f"mould {mould}")
        prep = prep or p
    return out, prep


def clip_frame(bundle, frame):
    """Target frame with the continuous inputs clipped to the mould A range of
    the frozen scaler. Returns the frame and the share of parts that had at
    least one input clipped."""
    scaler, _ = C.unwrap_pipeline(bundle["estimator"])
    feats = bundle["features"]
    lo, hi = scaler.data_min_[:len(feats)], scaler.data_max_[:len(feats)]
    out = frame.copy()
    outside = np.zeros(len(out), bool)
    for j, f in enumerate(feats):
        x = out[f].values.astype(float)
        outside |= (x < lo[j]) | (x > hi[j])
        out[f] = np.clip(x, lo[j], hi[j])
    return out, float(outside.mean())


def scaled_continuous(estimator, frame, feats):
    """Continuous inputs after the frozen mould A scaler."""
    X, _ = C.design_matrix(frame, feats)
    scaler, _ = C.unwrap_pipeline(estimator)
    return scaler.transform(X)[:, :len(feats)]


# =============================================================================
# ACCURACY, NOISE CORRECTION AND DEGRADATION
# =============================================================================
def source_context(char, oof, bundle, model="KAN"):
    y = oof["__y"].values
    pred = oof[f"pred_{model}"].values
    st = C.shot_stats(y, pred, oof["__shot"].values, oof["__cav"].values)
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    sigma = float(np.sqrt(st[:, 2].sum() / max(st[:, 3].sum(), 1)))
    rb, sb = C.bootstrap_shot_stats(st, N_BOOT, seed=C.RANDOM_STATE)
    return dict(rmse=rmse, sigma=sigma, rmse_corr=C.corrected_rmse(rmse, sigma),
                rmse_b=rb, sigma_b=sb, stats=st,
                corr_b=np.sqrt(np.maximum(rb ** 2 - sb ** 2, 0.0)),
                n_shots=len(st), y=y, pred=pred)


def noise_flag(n_shots, sigma, lo, hi):
    wide = (hi - lo) / (2 * sigma) > NOISE_MAX_REL_HALFWIDTH if sigma > 0 else True
    return bool(n_shots < NOISE_MIN_SHOTS or wide)


def evaluate(char, mould, variant, frame, bundle, src, pred=None):
    """Score a frozen network ensemble on one target frame."""
    scale = C.CHAR_META[char]["scale"]
    est, feats = bundle["estimator"], bundle["features"]
    model = bundle["model_name"]
    X, _ = C.design_matrix(frame, feats)
    if pred is None:
        members = est.predict_members(X)
        pred = members.mean(axis=0)
        seed_rmse = np.sqrt(np.mean((members - frame["__y"].values) ** 2, axis=1))
    else:
        seed_rmse = np.full(1, np.nan)
    y = frame["__y"].values
    shots = frame["__shot"].values
    cav = frame["__cav"].values
    met = C.regression_metrics(y, pred)
    st = C.shot_stats(y, pred, shots, cav)
    sigma = float(np.sqrt(st[:, 2].sum() / max(st[:, 3].sum(), 1)))
    rb, sb = C.bootstrap_shot_stats(st, N_BOOT, seed=C.RANDOM_STATE + 1)
    corr_b = np.sqrt(np.maximum(rb ** 2 - sb ** 2, 0.0))
    rmse_corr = C.corrected_rmse(met["rmse"], sigma)
    seed_corr = np.sqrt(np.maximum(seed_rmse ** 2 - sigma ** 2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        dr_obs_b = rb / src["rmse_b"]
        dr_cor_b = np.where(src["corr_b"] > 0, corr_b / src["corr_b"], np.nan)
    T = bundle["tolerance_band"]
    thr = C.ACCEPTANCE_FRACTION * T
    e = pred - y
    cav_bias = {c: float(np.mean(e[cav == c])) for c in C.CAVITY_NUMBERS if np.any(cav == c)}
    cav_part = np.array([cav_bias[c] for c in cav]) - met["bias"]
    mse = met["rmse"] ** 2
    if model == "KAN":
        cov, cov0 = C.kan_grid_coverage(est, X, bundle["kan_profile"])
    else:
        cov = cov0 = np.full(len(X), np.nan)
    knn = bundle["knn"].score(frame[feats].values)
    s_lo, s_hi = C.ci(sb)
    tl = C.transfer_limit(src["stats"], len(st), N_BOOT, seed=C.RANDOM_STATE + 7)
    v_cor = C.transfer_verdict(rmse_corr, tl["rmse_A_corrected"], tl["limit_corrected"])
    v_obs = C.transfer_verdict(met["rmse"], tl["rmse_A"], tl["limit_observed"])
    row = dict(
        characteristic=char, feature_space=C.FEATURE_SPACE, model=model, mould=mould,
        variant=variant, n_parts=met["n"], n_shots=int(len(st)),
        rmse=met["rmse"] * scale,
        rmse_seed_min=float(np.nanmin(seed_rmse)) * scale, rmse_seed_max=float(np.nanmax(seed_rmse)) * scale,
        rmse_corrected_seed_min=float(np.nanmin(seed_corr)) * scale,
        rmse_corrected_seed_max=float(np.nanmax(seed_corr)) * scale,
        sd_response=float(np.std(y, ddof=1)) * scale, rmse_lo=C.ci(rb)[0] * scale, rmse_hi=C.ci(rb)[1] * scale,
        sigma_noise=sigma * scale, sigma_lo=s_lo * scale, sigma_hi=s_hi * scale,
        noise_uncertain=noise_flag(len(st), sigma, s_lo, s_hi),
        rmse_corrected=rmse_corr * scale,
        rmse_corrected_lo=C.ci(corr_b)[0] * scale, rmse_corrected_hi=C.ci(corr_b)[1] * scale,
        rmse_A=src["rmse"] * scale, rmse_A_corrected=src["rmse_corr"] * scale,
        dr_observed=met["rmse"] / src["rmse"],
        dr_observed_lo=C.ci(dr_obs_b)[0], dr_observed_hi=C.ci(dr_obs_b)[1],
        dr_corrected=(rmse_corr / src["rmse_corr"]) if src["rmse_corr"] > 0 else np.nan,
        dr_corrected_lo=C.ci(dr_cor_b)[0], dr_corrected_hi=C.ci(dr_cor_b)[1],
        mae=met["mae"] * scale, bias=met["bias"] * scale,
        bias_share_of_mse=met["bias"] ** 2 / mse if mse > 0 else np.nan,
        cavity_bias_share_of_mse=float(np.mean(cav_part ** 2)) / mse if mse > 0 else np.nan,
        tolerance_band=T * scale, threshold=thr * scale,
        accepted_observed=bool(met["rmse"] < thr),
        accepted_corrected=bool(rmse_corr < thr),
        accepted_corrected_upper_ci=bool(C.ci(corr_b)[1] < thr),
        transfer_sd=tl["sd_corrected"] * scale,
        transfer_limit=tl["limit_corrected"] * scale,
        transfer_dr_limit=(tl["limit_corrected"] / tl["rmse_A_corrected"]
                           if tl["rmse_A_corrected"] > 0 else np.nan),
        transfer_z=((rmse_corr - tl["rmse_A_corrected"]) / tl["sd_corrected"]
                    if tl["sd_corrected"] > 0 else np.nan),
        transfer_verdict=v_cor, transfer_accepted=v_cor != "rejected",
        transfer_sd_observed=tl["sd_observed"] * scale,
        transfer_limit_observed=tl["limit_observed"] * scale,
        transfer_verdict_observed=v_obs,
        transfer_accepted_observed=v_obs != "rejected",
        coverage_mean=float(np.nanmean(cov)) if np.isfinite(cov).any() else np.nan,
        coverage_input_mean=float(np.nanmean(cov0)) if np.isfinite(cov0).any() else np.nan,
        **{f"bias_cavity_{c}": v * scale for c, v in cav_bias.items()})
    parts = pd.DataFrame(dict(characteristic=char, feature_space=C.FEATURE_SPACE, model=model,
                              mould=mould, variant=variant, shot=shots, cav=cav,
                              time=frame["__time"].values, y=y * scale, pred=pred * scale,
                              coverage=cov, coverage_input=cov0, knn=knn))
    return row, parts


def source_row(char, bundle, src, oof):
    scale = C.CHAR_META[char]["scale"]
    thr = C.ACCEPTANCE_FRACTION * bundle["tolerance_band"]
    s_lo, s_hi = C.ci(src["sigma_b"])
    met = C.regression_metrics(src["y"], src["pred"])
    model = bundle["model_name"]
    cov = oof["kan_coverage"] if model == "KAN" else pd.Series([np.nan])
    return dict(characteristic=char, feature_space=C.FEATURE_SPACE, model=model, mould="A",
                variant="nested CV", n_parts=met["n"], n_shots=src["n_shots"],
                rmse=src["rmse"] * scale, rmse_lo=C.ci(src["rmse_b"])[0] * scale,
                rmse_hi=C.ci(src["rmse_b"])[1] * scale,
                sigma_noise=src["sigma"] * scale, sigma_lo=s_lo * scale, sigma_hi=s_hi * scale,
                noise_uncertain=noise_flag(src["n_shots"], src["sigma"], s_lo, s_hi),
                rmse_corrected=src["rmse_corr"] * scale,
                rmse_corrected_lo=C.ci(src["corr_b"])[0] * scale,
                rmse_corrected_hi=C.ci(src["corr_b"])[1] * scale,
                rmse_A=src["rmse"] * scale, rmse_A_corrected=src["rmse_corr"] * scale,
                dr_observed=1.0, dr_corrected=1.0, mae=met["mae"] * scale,
                bias=met["bias"] * scale, sd_response=float(np.std(src["y"], ddof=1)) * scale,
                tolerance_band=bundle["tolerance_band"] * scale, threshold=thr * scale,
                accepted_observed=bool(src["rmse"] < thr),
                accepted_corrected=bool(src["rmse_corr"] < thr),
                accepted_corrected_upper_ci=bool(C.ci(src["corr_b"])[1] < thr),
                coverage_mean=float(np.nanmean(cov)) if model == "KAN" else np.nan,
                coverage_input_mean=float(np.nanmean(oof["kan_coverage_input"]))
                if model == "KAN" else np.nan)


# =============================================================================
# DISTANCE: MOULD LEVEL, SHOT BLOCKS AND SHIFT SWEEP
# =============================================================================
def mould_shift(char, bundle, A, targets):
    """MMD^2 of each target against mould A, mean feature shift in mould A SD
    units and response shift."""
    scale = C.CHAR_META[char]["scale"]
    est, feats = bundle["estimator"], bundle["features"]
    XA = scaled_continuous(est, A, feats)
    XT = {m: scaled_continuous(est, fr, feats) for m, fr in targets.items()}
    gamma, mult = C.choose_gamma(XA, list(XT.values()))
    # MMD^2 between two random halves of mould A, for comparison
    shots = A["__shot"].unique()
    rng = np.random.RandomState(C.RANDOM_STATE)
    half = set(rng.choice(shots, len(shots) // 2, replace=False))
    h = A["__shot"].isin(half).values
    mmd_AA, _ = C.mmd2(XA[h], XA[~h], gamma)
    sdA = A[feats].std(ddof=1).replace(0, np.nan)
    rows = []
    for m, fr in targets.items():
        mm, p = C.mmd2(XA, XT[m], gamma, n_perm=MMD_PERMUTATIONS)
        z = ((fr[feats].mean() - A[feats].mean()) / sdA).abs()
        rows.append(dict(characteristic=char, feature_space=C.FEATURE_SPACE, mould=m,
                         n_features=len(feats), features=";".join(feats),
                         mmd2=mm, mmd_p=p, mmd2_A_halves=mmd_AA,
                         mmd2_share_of_max=mm / C.MMD_MAX, bandwidth_multiplier=mult,
                         gamma=gamma,
                         mean_abs_feature_shift_sd=float(np.nanmean(z)),
                         max_abs_feature_shift_sd=float(np.nanmax(z)),
                         label_shift=(fr["__y"].mean() - A["__y"].mean()) * scale,
                         label_shift_sd=(fr["__y"].mean() - A["__y"].mean())
                         / A["__y"].std(ddof=1)))
    return pd.DataFrame(rows), gamma, XA


def shot_blocks(char, bundle, targets, XA, gamma, src, parts):
    """Consecutive blocks of about BLOCK_SHOTS shots per target mould, each with
    its own noise-corrected RMSE and MMD^2."""
    scale = C.CHAR_META[char]["scale"]
    est, feats = bundle["estimator"], bundle["features"]
    total = sum(fr["__shot"].nunique() for fr in targets.values())
    b = BLOCK_SHOTS if total >= MIN_TOTAL_BLOCKS * BLOCK_SHOTS else \
        max(MIN_BLOCK_SHOTS, total // MIN_TOTAL_BLOCKS)
    rows = []
    for m, fr in targets.items():
        t = pd.to_datetime(fr["__time"], errors="coerce")
        order = fr.assign(_t=t).groupby("__shot")["_t"].min().sort_values(kind="mergesort").index
        nb = max(1, int(round(len(order) / b)))
        P = parts[(parts.mould == m)].reset_index(drop=True)
        Xs = scaled_continuous(est, fr, feats)
        for k, chunk in enumerate(np.array_split(np.asarray(order), nb)):
            idx = fr["__shot"].isin(set(chunk)).values
            e = (P["pred"].values[idx] - P["y"].values[idx]) / scale
            rmse = float(np.sqrt(np.mean(e ** 2)))
            st = C.shot_stats(P["y"].values[idx] / scale, P["pred"].values[idx] / scale,
                              P["shot"].values[idx], P["cav"].values[idx])
            sig = float(np.sqrt(st[:, 2].sum() / max(st[:, 3].sum(), 1)))
            rc = C.corrected_rmse(rmse, sig)
            mm, _ = C.mmd2(XA, Xs[idx], gamma)
            rows.append(dict(characteristic=char, feature_space=C.FEATURE_SPACE, mould=m,
                             block=k, n_shots=len(chunk), n_parts=int(idx.sum()),
                             rmse=rc * scale, rmse_observed=rmse * scale, sigma_noise=sig * scale,
                             dr=rc / src["rmse_corr"], mmd2=mm,
                             coverage_mean=float(P["coverage"].values[idx].mean()),
                             bias=float(np.mean(e)) * scale))
    return pd.DataFrame(rows), b


def shift_sweep(char, folds, A, targets, src):
    """Shift sweep on held-out mould A parts.

    The test inputs of each outer fold are moved by r * u (mould A SD units),
    u pointing towards a target mould or in a random direction. The fold KAN
    predicts them with the labels unchanged. dr = corrected RMSE / corrected
    out-of-fold RMSE of mould A."""
    sig_A, rmse_A = src["sigma"], src["rmse_corr"]
    sig_T = {m: C.noise_floor(fr)["sigma_noise"] for m, fr in targets.items()}
    y_all = A["__y"].values
    per_fold = []
    r_obs = []
    for fi, res in enumerate(folds):
        feats = res["features"]
        p = len(feats)
        est = res["kan_estimator"]
        Xtr, Xte = res["Xtr"], res["Xte"]
        te = res["test_index"]
        sd = Xtr[:, :p].std(axis=0, ddof=1)
        sd = np.where(sd > 0, sd, np.nan)
        medA = np.median(Xtr[:, :p], axis=0)
        dirs = {}
        for m, fr in targets.items():
            d = (np.median(fr[feats].values, axis=0) - medA) / sd
            d = np.nan_to_num(d)
            r = float(np.linalg.norm(d))
            r_obs.append(r)
            dirs[f"towards {m}"] = d / r if r > 0 else d
        rng = np.random.RandomState(C.RANDOM_STATE + 100 + fi)
        for j in range(SWEEP_RANDOM_DIRECTIONS):
            v = rng.normal(size=p)
            dirs[f"random {j + 1}"] = v / np.linalg.norm(v)
        scaler, _ = C.unwrap_pipeline(est)
        Ztr = scaler.transform(Xtr)[:, :p]
        ZT = {m: scaled_continuous(est, fr, feats) for m, fr in targets.items()}
        gamma, _ = C.choose_gamma(Ztr, list(ZT.values()))
        obs = {}
        for m, fr in targets.items():
            XT, _ = C.design_matrix(fr, feats)
            pt = est.predict(XT)
            obs[m] = (C.corrected_rmse(float(np.sqrt(np.mean((pt - fr["__y"].values) ** 2))), sig_T[m]),
                      C.mmd2(Ztr, ZT[m], gamma)[0])
        per_fold.append(dict(est=est, Xte=Xte, te=te, p=p, sd=np.nan_to_num(sd),
                             dirs=dirs, Ztr=Ztr, scaler=scaler, gamma=gamma, obs=obs))
    R = max(SWEEP_OVERSHOOT * max(r_obs), SWEEP_MIN_NORM)
    rows = []
    labels = list(per_fold[0]["dirs"])
    for lab in labels:
        for frac in SWEEP_FRACTIONS:
            se, mm = [], []
            for f in per_fold:
                X = f["Xte"].copy()
                X[:, :f["p"]] += frac * R * f["dirs"][lab] * f["sd"]
                pr = f["est"].predict(X)
                se.append((pr - y_all[f["te"]]) ** 2)
                Z = f["scaler"].transform(X)[:, :f["p"]]
                mm.append(C.mmd2(f["Ztr"], Z, f["gamma"])[0])
            rmse = C.corrected_rmse(float(np.sqrt(np.mean(np.concatenate(se)))), sig_A)
            rows.append(dict(characteristic=char, feature_space=C.FEATURE_SPACE,
                             direction=lab, kind="target" if lab.startswith("towards")
                             else "random", fraction=frac, shift_norm_sd=frac * R,
                             mmd2=float(np.mean(mm)), dr=rmse / rmse_A))
    sweep = pd.DataFrame(rows)
    obs_rows = []
    for m in targets:
        obs_rows.append(dict(characteristic=char, feature_space=C.FEATURE_SPACE, mould=m,
                             dr_fold_models=float(np.mean([f["obs"][m][0] for f in per_fold]))
                             / rmse_A,
                             mmd2_fold_models=float(np.mean([f["obs"][m][1] for f in per_fold])),
                             shift_norm_sd=float(np.mean(r_obs[list(targets).index(m)::len(targets)]))))
    return sweep, pd.DataFrame(obs_rows), R


def thesis_tests(char, sweep, blocks):
    """Spearman rho between distance and degradation with bootstrap intervals."""
    out = dict(characteristic=char, feature_space=C.FEATURE_SPACE)
    # the unshifted point is shared by all directions; count it once
    sw = pd.concat([sweep[sweep.fraction > 0], sweep[sweep.fraction == 0].head(1)])
    s_all = C.spearman_ci(sw["mmd2"], sw["dr"])
    s_tar = C.spearman_ci(sw.loc[sw.kind == "target", "mmd2"], sw.loc[sw.kind == "target", "dr"])
    s_ran = C.spearman_ci(sw.loc[sw.kind == "random", "mmd2"], sw.loc[sw.kind == "random", "dr"])
    b_all = C.spearman_ci(blocks["mmd2"], blocks["rmse"])
    for k, s in (("sweep", s_all), ("sweep_target", s_tar), ("sweep_random", s_ran),
                 ("blocks", b_all)):
        for kk, v in s.items():
            out[f"{k}_{kk}"] = v
    for m in sorted(blocks["mould"].unique()):
        sub = blocks[blocks.mould == m]
        s = C.spearman_ci(sub["mmd2"], sub["rmse"]) if len(sub) >= 6 else \
            dict(rho=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=len(sub))
        for kk, v in s.items():
            out[f"blocks_{m}_{kk}"] = v
    out["sweep_supported"] = bool(np.isfinite(s_all["lo"]) and s_all["lo"] > 0)
    out["blocks_supported"] = bool(np.isfinite(b_all["lo"]) and b_all["lo"] > 0)
    return out


# =============================================================================
# KAN GRID COVERAGE VERSUS THE kNN DISTANCE
# =============================================================================
def trust_analysis(char, parts, oof, rmse_A):
    scale = C.CHAR_META[char]["scale"]
    rows = []
    covA = oof["kan_coverage"].values
    knnA = oof["knn_distance"].values
    groups = [(m, parts[parts.mould == m]) for m in sorted(parts.mould.unique())]
    groups.append(("pooled", parts))
    for m, P in groups:
        err = np.abs(P["pred"].values - P["y"].values) / scale
        large = err > LARGE_ERROR_FACTOR * rmse_A
        cov, knn = P["coverage"].values, P["knn"].values
        lab = np.r_[np.zeros(len(covA), bool), np.ones(len(cov), bool)]
        mw = sp_stats.mannwhitneyu(covA, cov, alternative="greater")
        rows.append(dict(
            characteristic=char, feature_space=C.FEATURE_SPACE, mould=m,
            coverage_A=float(np.nanmean(covA)), coverage_T=float(np.mean(cov)),
            share_full_coverage_A=float(np.nanmean(covA >= 0.999)),
            share_full_coverage_T=float(np.mean(cov >= 0.999)),
            batch_auroc_coverage=C.auroc(np.r_[1 - covA, 1 - cov], lab),
            batch_auroc_knn=C.auroc(np.r_[knnA, knn], lab),
            batch_mannwhitney_p=float(mw.pvalue),
            share_large_errors=float(np.mean(large)),
            auroc_large_coverage=C.auroc(1 - cov, large),
            auroc_large_knn=C.auroc(knn, large),
            spearman_coverage=float(sp_stats.spearmanr(1 - cov, err)[0])
            if np.ptp(cov) > 0 else np.nan,
            spearman_knn=float(sp_stats.spearmanr(knn, err)[0])))
    return pd.DataFrame(rows)


# =============================================================================
# REPORT
# =============================================================================
def write_report(metrics, shift, thesis, trust, out):
    L = []
    A = L.append
    A("=" * 79)
    A(f"PAPER 7 - ZERO-SHOT TEST OF THE MOULD A KAN  ({C.FEATURE_SPACE} feature space)")
    A(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    A("=" * 79)
    for ch in metrics["characteristic"].unique():
        u = C.CHAR_META[ch]["report_unit"]
        A(f"\n{C.CHAR_META[ch]['label']}  (10 % of tolerance "
          f"{metrics[metrics.characteristic == ch]['threshold'].iloc[0]:.4g} {u}, "
          f"transfer limit RMSE*_A + 3 s_A(n_T) per mould)")
        A(f"  {'mould':<6}{'variant':<11}{'RMSE':>9}{'sigma':>8}{'RMSEcorr':>10}"
          f"{'DRobs [95% CI]':>22}{'DRcorr [95% CI]':>22}{'limit':>9}{'transfer':>14}{'cov':>6}")
        for r in metrics[(metrics.characteristic == ch) & (metrics.model == "KAN")].itertuples():
            dro = f"{r.dr_observed:.2f} [{r.dr_observed_lo:.2f}, {r.dr_observed_hi:.2f}]" \
                if r.mould != "A" else "1"
            drc = f"{r.dr_corrected:.2f} [{r.dr_corrected_lo:.2f}, {r.dr_corrected_hi:.2f}]" \
                if r.mould != "A" else "1"
            A(f"  {r.mould:<6}{r.variant:<11}{r.rmse:>9.4g}{r.sigma_noise:>8.3g}"
              f"{r.rmse_corrected:>10.4g}{dro:>22}{drc:>22}"
              f"{(r.transfer_limit if r.mould != 'A' else float('nan')):>9.4g}"
              f"{(C.TRANSFER_LABELS[r.transfer_verdict] if r.mould != 'A' else '-'):>14}"
              f"{r.coverage_mean:>6.2f}"
              + ("  noise floor uncertain" if r.noise_uncertain else ""))
        for r in shift[shift.characteristic == ch].itertuples():
            A(f"  MMD2 A-{r.mould} {r.mmd2:.3f} (p {C._fmt_p(r.mmd_p)}, A halves "
              f"{r.mmd2_A_halves:.3f}, width x{r.bandwidth_multiplier}), mean feature shift "
              f"{r.mean_abs_feature_shift_sd:.1f} SD, label shift {r.label_shift_sd:+.2f} SD")
        t = thesis[thesis.characteristic == ch].iloc[0]
        A(f"  distance thesis: sweep rho {t.sweep_rho:.2f} [{t.sweep_lo:.2f}, {t.sweep_hi:.2f}] "
          f"(n {t.sweep_n}), shot blocks rho {t.blocks_rho:.2f} [{t.blocks_lo:.2f}, "
          f"{t.blocks_hi:.2f}] (n {t.blocks_n})")
        for r in trust[(trust.characteristic == ch)].itertuples():
            A(f"  trust {r.mould:<4} coverage A {r.coverage_A:.2f} -> {r.coverage_T:.2f}, "
              f"batch AUROC {r.batch_auroc_coverage:.2f} (kNN {r.batch_auroc_knn:.2f}), "
              f"large-error AUROC {r.auroc_large_coverage:.2f} (kNN {r.auroc_large_knn:.2f})")
    A("=" * 79)
    with open(os.path.join(out, "CrossMould_Report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Zero-shot test of the frozen mould A ensembles")
    ap.add_argument("--feature-space", default="raw", choices=C.FEATURE_SPACES)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--results-root", default=RESULTS_ROOT)
    ap.add_argument("--chars", nargs="+", default=C.CHARACTERISTICS, choices=C.CHARACTERISTICS)
    ap.add_argument("--clip-only", action="store_true",
                    help="only recompute CrossMould_Clip.csv (inputs clipped to the mould A range)")
    args = ap.parse_args()
    C.set_feature_space(args.feature_space)
    space_dir = os.path.join(args.results_root, args.feature_space)
    out = os.path.join(space_dir, "CrossMould")
    os.makedirs(out, exist_ok=True)
    logger = C.get_logger("P7Test", os.path.join(out, "P7_Test.log"))
    logger.info("=" * 79 + f"\nPAPER 7 - ZERO-SHOT TEST ({C.FEATURE_SPACE} feature space)\n"
                + "=" * 79)
    acc = {k: [] for k in ("metrics", "parts", "shift", "blocks", "sweep", "sweep_obs",
                           "thesis", "trust", "data", "clip")}
    for ch in args.chars:
        try:
            t0 = time.time()
            src_all = {m: load_source(space_dir, ch, m) for m in C.NETWORKS}
            bundle, A, oof, folds = src_all["KAN"]
            assert bundle.get("feature_space", "raw") == C.FEATURE_SPACE, "feature space mismatch"
            logger.info(f"\n  {ch}: networks with features {bundle['features']}")
            srcs = {m: source_context(ch, oof, src_all[m][0], m) for m in C.NETWORKS}
            for m in C.NETWORKS:
                acc["metrics"].append(source_row(ch, src_all[m][0], srcs[m], oof))
            targets, parts_l = {}, []
            for md in C.TARGET_MOULDS:
                fr, prep = load_target(args.data_dir, md, ch, logger)
                targets[md] = fr["full"]
                sc = C.CHAR_META[ch]["scale"]
                acc["data"].append(dict(
                    characteristic=ch, feature_space=C.FEATURE_SPACE, mould=md,
                    n_before=prep["n_before"], n_after=prep["n_after"],
                    n_removed=prep["n_removed"], n_shots=prep["n_shots_after"],
                    shapiro_p=prep["shapiro_p"], transform=prep["transform"],
                    boxcox_lambda=prep.get("boxcox_lambda"),
                    mean=float(fr["full"]["__y"].mean()) * sc,
                    sd=float(fr["full"]["__y"].std(ddof=1)) * sc))
                # same ensembles, inputs clipped to the mould A range
                for m in C.NETWORKS:
                    fc, share = clip_frame(src_all[m][0], fr["full"])
                    row, _ = evaluate(ch, md, "clipped", fc, src_all[m][0], srcs[m])
                    row["share_parts_clipped"] = share
                    acc["clip"].append(row)
                    logger.info(f"    {md} {m:<4} clipped  RMSE corrected {row['rmse_corrected']:.4g} "
                                f"({share:.0%} of parts with a clipped input)")
                if args.clip_only:
                    continue
                jobs = [(var, frame, m, None) for var, frame in fr.items() for m in C.NETWORKS]
                for var, frame, m, pred in jobs:
                    row, parts = evaluate(ch, md, var, frame, src_all[m][0], srcs[m], pred=pred)
                    acc["metrics"].append(row)
                    if var == "full":
                        parts_l.append(parts)
                    logger.info(f"    {md} {m:<4} {var:<8} RMSE {row['rmse']:.4g} (corrected "
                                f"{row['rmse_corrected']:.4g}) DR {row['dr_corrected']:.2f}  "
                                f"transfer {C.TRANSFER_LABELS[row['transfer_verdict']]} "
                                f"(limit {row['transfer_limit']:.4g})")
            if args.clip_only:
                continue
            parts = pd.concat(parts_l, ignore_index=True)
            acc["parts"].append(parts)
            kparts = parts[(parts.model == "KAN") & (parts.variant == "full")].reset_index(drop=True)
            shift, gamma, XA = mould_shift(ch, bundle, A, targets)
            acc["shift"].append(shift)
            blocks, bsize = shot_blocks(ch, bundle, targets, XA, gamma, srcs["KAN"], kparts)
            acc["blocks"].append(blocks)
            sweep, sweep_obs, R = shift_sweep(ch, folds, A, targets, srcs["KAN"])
            acc["sweep"].append(sweep)
            acc["sweep_obs"].append(sweep_obs)
            th = thesis_tests(ch, sweep, blocks)
            th.update(block_size_shots=bsize, sweep_range_sd=R)
            acc["thesis"].append(th)
            acc["trust"].append(trust_analysis(ch, kparts, oof, srcs["KAN"]["rmse"]))
            logger.info("    MMD2 " + ", ".join(f"{r.mould} {r.mmd2:.3f}" for r in shift.itertuples())
                        + f"; sweep rho {th['sweep_rho']:.2f}, blocks rho {th['blocks_rho']:.2f}"
                        f"  ({time.time() - t0:.0f} s)")
        except Exception as exc:
            logger.error(f"  {ch} FAILED: {exc}\n{traceback.format_exc()}")
    frames = {k: (pd.concat(v, ignore_index=True) if v and isinstance(v[0], pd.DataFrame)
                  else pd.DataFrame(v)) for k, v in acc.items()}
    names = dict(metrics="Metrics", parts="Predictions", shift="Shift", blocks="Blocks",
                 sweep="Sweep", sweep_obs="SweepObserved", thesis="DistanceThesis",
                 trust="Trust", data="TargetData", clip="Clip")
    if args.clip_only:
        frames = {"clip": frames["clip"]}
    for k, df in frames.items():
        df.to_csv(os.path.join(out, f"CrossMould_{names[k]}.csv"), index=False)
    if "metrics" in frames and len(frames["metrics"]):
        write_report(frames["metrics"], frames["shift"], frames["thesis"], frames["trust"], out)
    logger.info(f"\n  Results written to {out}")


if __name__ == "__main__":
    main()
