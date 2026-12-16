"""
Stage 1: train and freeze the KAN and MLP ensembles of the source mould A.

Runs once per feature space (--feature-space raw | dimensionless |
standardised) and per characteristic (gear diameter = MDK, viscosity, tensile
force).

  1. Load mould A, screen the sensors and remove response outliers per cavity.
  2. Nested shot-grouped CV (outer 4 folds). In every outer training part the
     three-stage feature selection runs again (variance, Pearson redundancy,
     permutation-importance consensus of MLP and KAN with the two-sigma rule)
     and an inner 4-fold grid search picks the network size. Each network is
     then refitted as an ensemble of five seeds.
  3. Pooled out-of-fold RMSE, noise floor and noise-corrected RMSE.
  4. Final selection and grid search on all of mould A, refit, and one frozen
     bundle per network (ensemble, features, scalers, KAN grid occupancy,
     kNN reference, mould A statistics).

Outputs in <out-root>/<feature space>/:
  MouldA/<char>/            CV results, selection tables, report, checkpoints
  MouldA/A_NestedCV_Summary.csv
  Models/<char>/<char>_KAN_bundle.joblib, <char>_MLPN_bundle.joblib, *_meta.json

Finished folds are checkpointed, so a stopped run continues where it ended.

  python P7_Train_MouldA.py --feature-space raw --data-dir <folder> --out-root <folder>
"""

import os
import sys
import json
import time
import pickle
import shutil
import argparse
import itertools
import traceback
from collections import Counter

import numpy as np
import pandas as pd
import joblib
from sklearn.inspection import permutation_importance

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import p7_common as C                                                # noqa: E402

# =============================================================================
# CONFIGURATION
# =============================================================================
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
OUT_ROOT = os.path.join(SCRIPT_DIR, "P7_Results")
OUT_DIR = OUT_ROOT

OUTER_FOLDS = 4
OUTER_REPEATS = 1
INNER_FOLDS = 4

# feature selection
CV_VARIANCE_THRESHOLD = 0.01
PEARSON_CORR_THRESHOLD = 0.90
PERMUTATION_N_REPEATS = 30
FS_CV_FOLDS = 4
ALWAYS_KEEP_CAVITY_FEATURES = True   # keep own-cavity pressures that pass stages 1 and 2

# grids of the inner grid search
HP_GRIDS = {
    "KAN": {"hidden_dims": [(16, 8), (32, 16)], "n_grid": [3, 5]},
    "MLPN": {"hidden_dims": [(16, 8), (32, 16), (64, 32), (128, 64)]},
}

MODELS = list(C.NETWORKS)
FS_MODELS = list(C.MODEL_NAMES)


# =============================================================================
# FEATURE SELECTION
# =============================================================================
def stage1_variance(frame, candidates):
    rows = []
    for f in candidates:
        # standardised candidates are screened on their raw column
        x = frame[C.raw_name(f)].values.astype(float)
        mu, sd = float(np.mean(x)), float(np.std(x, ddof=1))
        cv = sd / abs(mu) if mu != 0 else np.inf
        rows.append(dict(feature=f, mean=mu, sd=sd, cv=cv,
                         kept=bool(cv >= CV_VARIANCE_THRESHOLD)))
    df = pd.DataFrame(rows).sort_values("cv", ascending=False)
    return [r.feature for r in df.itertuples() if r.kept], df


def stage2_pearson(frame, features):
    y = frame["__y"].values.astype(float)
    M = frame[features].values.astype(float)
    with np.errstate(invalid="ignore"):
        corr = np.corrcoef(M, rowvar=False)
    tcorr = {f: abs(float(np.corrcoef(M[:, i], y)[0, 1])) for i, f in enumerate(features)}
    dropped, pairs = set(), []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            r = corr[i, j]
            if not np.isfinite(r) or abs(r) < PEARSON_CORR_THRESHOLD:
                continue
            fi, fj = features[i], features[j]
            if fi in dropped or fj in dropped:
                continue
            loser = fi if tcorr[fi] < tcorr[fj] else fj
            dropped.add(loser)
            pairs.append(dict(a=fi, b=fj, r=float(r), dropped=loser))
    return [f for f in features if f not in dropped], pairs


def stage3_consensus(frame, features):
    """Permutation importances of the MLP and the KAN, averaged with weights
    1 / out-of-fold RMSE."""
    y = frame["__y"].values.astype(float)
    X = np.hstack([frame[features].values.astype(float),
                   frame[C.ONEHOT_COLS].values.astype(float)])
    splits = C.grouped_splits(frame["__shot"].values, FS_CV_FOLDS, 1)
    per_model, model_rmse = {}, {}
    for name in FS_MODELS:
        imps, rmses = [], []
        for _, _, tr, te in splits:
            est = C.build_estimator(name)
            est.fit(X[tr], y[tr])
            pred = est.predict(X[te])
            rmses.append(float(np.sqrt(np.mean((y[te] - pred) ** 2))))
            pi = permutation_importance(est, X[te], y[te],
                                        n_repeats=PERMUTATION_N_REPEATS,
                                        random_state=C.RANDOM_STATE, n_jobs=1,
                                        scoring="neg_root_mean_squared_error")
            imp = np.clip(np.asarray(pi.importances_mean)[:len(features)], 0, None)
            lo, hi = imp.min(), imp.max()
            imps.append((imp - lo) / (hi - lo) if hi > lo else np.zeros_like(imp))
        per_model[name] = np.vstack(imps)
        model_rmse[name] = float(np.mean(rmses))
    inv = {m: 1.0 / r for m, r in model_rmse.items() if r > 0}
    tot = sum(inv.values())
    w = {m: v / tot for m, v in inv.items()}
    names = list(per_model)
    means = np.vstack([per_model[m].mean(axis=0) for m in names])
    wv = np.array([w[m] for m in names])
    consensus = np.average(means, axis=0, weights=wv)
    spread = np.vstack([per_model[m] for m in names]).std(axis=0, ddof=1)
    peak = consensus.max() if consensus.max() > 0 else 1.0
    cons_n, spread_n = consensus / peak, spread / peak
    imp_df = pd.DataFrame(dict(feature=features, consensus=cons_n, sd=spread_n,
                               two_sigma=cons_n - 2 * spread_n > 0))
    imp_df = imp_df.sort_values("consensus", ascending=False).reset_index(drop=True)
    two_sigma = list(imp_df.loc[imp_df["two_sigma"], "feature"])
    # two-sigma rule: keep a signal whose consensus exceeds twice its spread over
    # folds and networks; the top signal is always kept
    selected = two_sigma if two_sigma else [imp_df.loc[0, "feature"]]
    return dict(importance=imp_df, selected=selected, rule="two-sigma",
                weights=w, model_rmse=model_rmse, two_sigma_set=two_sigma)


def run_feature_selection(frame):
    s1, var_df = stage1_variance(frame, C.CANDIDATE_FEATURES)
    s2, pairs = stage2_pearson(frame, s1)
    s3 = stage3_consensus(frame, s2)
    selected = list(s3["selected"])
    by_design = []
    if ALWAYS_KEEP_CAVITY_FEATURES:
        for f in C.OWN_CAVITY_FEATURES:
            if f in s2 and f not in selected:
                selected.append(f)
                by_design.append(f)
    order = {f: i for i, f in enumerate(s3["importance"]["feature"])}
    selected = sorted(dict.fromkeys(selected), key=lambda f: order.get(f, 99))
    return dict(stage1=s1, stage2=s2, selected=selected, by_design=by_design,
                rule=s3["rule"], importance=s3["importance"], variance=var_df,
                pairs=pairs, weights=s3["weights"], model_rmse=s3["model_rmse"],
                two_sigma_set=s3["two_sigma_set"])


# =============================================================================
# INNER GRID SEARCH (shot-grouped)
# =============================================================================
def grid_list(name):
    grid = HP_GRIDS[name]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])]


def inner_grid_search(name, X, y, groups):
    splits = C.grouped_splits(groups, INNER_FOLDS, 1, seed=C.RANDOM_STATE + 7)
    results = []
    for params in grid_list(name):
        rmses = []
        for _, _, tr, te in splits:
            est = C.build_estimator(name, params)
            est.fit(X[tr], y[tr])
            pred = est.predict(X[te])
            rmses.append(float(np.sqrt(np.mean((y[te] - pred) ** 2))))
        results.append(dict(params=params, rmse=float(np.mean(rmses)),
                            rmse_sd=float(np.std(rmses, ddof=1))))
    best = min(results, key=lambda r: r["rmse"])
    return best["params"], results


# =============================================================================
# NESTED CROSS-VALIDATION
# =============================================================================
# On mould A the standardised inputs are an affine map of the raw inputs, which
# the min-max scaler undoes, so the grid search would return the raw result.
# --reuse-params-from <raw output dir> takes the stored raw settings instead.
REUSE_PARAMS_FROM = None


def _reuse_dir(ck_path):
    rel = os.path.relpath(ck_path, OUT_DIR)
    return os.path.join(REUSE_PARAMS_FROM, rel)


def _reused_fold(ck_path, name):
    if not REUSE_PARAMS_FROM:
        return None
    p = _reuse_dir(ck_path)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as fh:
        d = pickle.load(fh)
    if name not in d.get("params", {}):
        return None
    return d["params"][name], d["inner"][name]


def run_outer_fold(frame, tr, te, logger, ck_path):
    """One outer fold. Selection and grid search are stored in ck_path, the
    refitted seed ensembles in <ck_path>_ens.pkl."""
    ens_path = ck_path.replace(".pkl", "_ens.pkl")
    if os.path.exists(ens_path):
        with open(ens_path, "rb") as fh:
            logger.info(f"    checkpoint found: {os.path.basename(ens_path)}")
            return pickle.load(fh)
    t0 = time.time()
    ftr = frame.iloc[tr].reset_index(drop=True)
    fte = frame.iloc[te].reset_index(drop=True)
    if os.path.exists(ck_path):
        with open(ck_path, "rb") as fh:
            design = pickle.load(fh)
    else:
        fs = run_feature_selection(ftr)
        design = dict(features=fs["selected"], rule=fs["rule"], test_index=te,
                      params={}, inner={})
    design = {k: design[k] for k in ("features", "rule", "test_index", "params", "inner")}
    feats = design["features"]
    logger.info(f"    selected {len(feats)} ({design['rule']}): {feats}")
    Xtr, _ = C.design_matrix(ftr, feats)
    Xte, _ = C.design_matrix(fte, feats)
    ytr = ftr["__y"].values
    yte = fte["__y"].values
    for name in MODELS:
        if name in design["params"]:
            continue
        reused = _reused_fold(ck_path, name)
        if reused is not None:
            design["params"][name], design["inner"][name] = reused
            logger.info(f"      {name}: hyperparameters reused from {REUSE_PARAMS_FROM}")
        else:
            design["params"][name], design["inner"][name] = inner_grid_search(
                name, Xtr, ytr, ftr["__shot"].values)
        with open(ck_path, "wb") as fh:
            pickle.dump(design, fh)
    out = dict(design, preds={}, member_preds={}, estimators={}, fit_seconds={})
    for name in MODELS:
        t1 = time.time()
        ens = C.fit_ensemble(name, design["params"][name], Xtr, ytr, ftr["__shot"].values)
        out["estimators"][name] = ens
        out["member_preds"][name] = ens.predict_members(Xte)
        out["preds"][name] = out["member_preds"][name].mean(axis=0)
        out["fit_seconds"][name] = time.time() - t1
        rm = float(np.sqrt(np.mean((yte - out["preds"][name]) ** 2)))
        logger.info(f"      {name:<4} {design['params'][name]}  ensemble outer RMSE {rm:.5g}  "
                    f"({out['fit_seconds'][name]:.0f} s)")
    out["kan_estimator"] = out["estimators"]["KAN"]
    out["Xtr"], out["Xte"] = Xtr, Xte
    out["kan_params_count"] = out["kan_estimator"].n_parameters() // len(C.SEEDS)
    knn = C.KNNApplicability().fit(ftr[feats].values)
    out["knn_score"] = knn.score(fte[feats].values)
    out["seconds"] = time.time() - t0
    with open(ens_path, "wb") as fh:
        pickle.dump(out, fh)
    return out


def nested_cv(frame, char, out_char, logger):
    ck_dir = os.path.join(out_char, "checkpoints")
    os.makedirs(ck_dir, exist_ok=True)
    splits = C.grouped_splits(frame["__shot"].values, OUTER_FOLDS, OUTER_REPEATS)
    n = len(frame)
    oof = {m: np.full(n, np.nan) for m in MODELS}
    oof_members = {m: np.full((len(C.SEEDS), n), np.nan) for m in MODELS}
    cov = np.full(n, np.nan)
    cov0 = np.full(n, np.nan)
    knn = np.full(n, np.nan)
    fold_rows, sel_counter, folds = [], Counter(), []
    for r, f, tr, te in splits:
        logger.info(f"\n  OUTER FOLD {r}.{f}: train {len(tr)} parts "
                    f"({frame['__shot'].iloc[tr].nunique()} shots), "
                    f"test {len(te)} parts")
        res = run_outer_fold(frame, tr, te, logger,
                             os.path.join(ck_dir, f"outer_{r}_{f}.pkl"))
        folds.append(res)
        for m in MODELS:
            oof[m][te] = res["preds"][m]
            oof_members[m][:, te] = res["member_preds"][m]
            met = C.regression_metrics(frame["__y"].values[te], res["preds"][m])
            met.update(model=m, repeat=r, fold=f, n_features=len(res["features"]),
                       params=json.dumps(res["params"][m], default=str))
            fold_rows.append(met)
        prof = C.kan_grid_profile(res["kan_estimator"], res["Xtr"], len(res["features"]))
        cov[te], cov0[te] = C.kan_grid_coverage(res["kan_estimator"], res["Xte"], prof)
        knn[te] = res["knn_score"]
        sel_counter.update(res["features"])
    return dict(oof=oof, oof_members=oof_members, coverage=cov, coverage_input=cov0, knn=knn,
                folds=pd.DataFrame(fold_rows), selection=sel_counter,
                n_outer=len(splits), fold_results=folds)


# =============================================================================
# DEPLOYMENT MODELS
# =============================================================================
def build_final_models(frame, char, floor, cv_summary, prep, logger, out_char,
                       models_dir):
    ck = os.path.join(out_char, "checkpoints", "deployment_fs.pkl")
    if os.path.exists(ck):
        fs = pickle.load(open(ck, "rb"))
        logger.info("    deployment selection loaded from checkpoint")
    else:
        fs = run_feature_selection(frame)
        pickle.dump(fs, open(ck, "wb"))
    feats = fs["selected"]
    logger.info(f"    deployment feature set ({len(feats)}, {fs['rule']}): {feats}")
    save_fs_report(fs, out_char, char)
    X, cols = C.design_matrix(frame, feats)
    y = frame["__y"].values
    groups = frame["__shot"].values
    knn = C.KNNApplicability().fit(frame[feats].values)
    mu_A = float(np.mean(y))
    T, T_rule = C.tolerance_band(char, mu_A)
    os.makedirs(models_dir, exist_ok=True)
    frame.to_csv(os.path.join(models_dir, f"{char}_MouldA_clean.csv"), index=False)
    final_rows = []
    for name in MODELS:
        path = os.path.join(models_dir, f"{char}_{name}_bundle.joblib")
        ckp = os.path.join(out_char, "checkpoints", f"deploy_hpo_{name}.pkl")
        if os.path.exists(path) and os.path.exists(ckp):
            logger.info(f"    {name}: bundle exists, skipped")
            hp = pickle.load(open(ckp, "rb"))
            final_rows.append(dict(model=name, params=json.dumps(hp[0], default=str)))
            continue
        t0 = time.time()
        if not os.path.exists(ckp) and REUSE_PARAMS_FROM and os.path.exists(_reuse_dir(ckp)):
            shutil.copy(_reuse_dir(ckp), ckp)
            logger.info(f"    {name}: deployment hyperparameters reused from {REUSE_PARAMS_FROM}")
        if os.path.exists(ckp):
            params, inner = pickle.load(open(ckp, "rb"))
        else:
            params, inner = inner_grid_search(name, X, y, groups)
            pickle.dump((params, inner), open(ckp, "wb"))
        est = C.fit_ensemble(name, params, X, y, groups)
        bundle = dict(
            characteristic=char, model_name=name, estimator=est, params=params,
            inner_grid=inner, features=feats, columns=cols,
            feature_space=C.FEATURE_SPACE,
            feature_selection_rule=fs["rule"],
            unit=C.CHAR_META[char]["unit"], scale=C.CHAR_META[char]["scale"],
            mu_A=mu_A, sd_A=float(np.std(y, ddof=1)), tolerance_band=T,
            tolerance_rule=T_rule, noise_floor_A=floor, preprocessing_A=prep,
            cv_metrics=cv_summary.get(name, {}), knn=knn,
            feature_mean_A=frame[feats].mean().to_dict(),
            feature_sd_A=frame[feats].std(ddof=1).to_dict(),
            feature_min_A=frame[feats].min().to_dict(),
            feature_max_A=frame[feats].max().to_dict(),
            cavity_offsets_A=floor["cavity_offsets"],
            n_train=int(len(y)), trained=time.strftime("%Y-%m-%d %H:%M:%S"))
        bundle["seeds"] = list(C.SEEDS)
        bundle["n_parameters_per_network"] = est.n_parameters() // len(C.SEEDS)
        bundle["epochs"] = [int(C.unwrap_pipeline(m)[1].epochs_run_) for m in est.members]
        if name == "KAN":
            bundle["kan_profile"] = C.kan_grid_profile(est, X, len(feats))
            bundle["kan_n_parameters"] = bundle["n_parameters_per_network"]
            cov_tr, _ = C.kan_grid_coverage(est, X, bundle["kan_profile"])
            bundle["kan_train_coverage_mean"] = float(np.mean(cov_tr))
        joblib.dump(bundle, path)
        with open(path.replace("_bundle.joblib", "_meta.json"), "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in bundle.items()
                       if k not in ("estimator", "knn", "kan_profile", "inner_grid")},
                      fh, indent=2, default=C.json_default)
        final_rows.append(dict(model=name, params=json.dumps(params, default=str)))
        logger.info(f"    {name}: final params {params}  ({time.time()-t0:.0f} s)")
    return fs, pd.DataFrame(final_rows)


# =============================================================================
# REPORTING AND FIGURES
# =============================================================================
def save_fs_report(fs, out_char, char):
    fs["variance"].to_csv(os.path.join(out_char, f"{char}_FS_Stage1_Variance.csv"), index=False)
    pd.DataFrame(fs["pairs"]).to_csv(os.path.join(out_char, f"{char}_FS_Stage2_Pairs.csv"), index=False)
    fs["importance"].to_csv(os.path.join(out_char, f"{char}_FS_Stage3_Consensus.csv"), index=False)
    with open(os.path.join(out_char, f"{char}_features_FINAL.txt"), "w") as fh:
        fh.write("\n".join(["CavityNumber (one-hot)"] + fs["selected"]) + "\n")


def summarise_cv(frame, cv, floor, char):
    """Pooled out-of-fold RMSE per ensemble, noise-corrected RMSE, single-seed
    range and the capability check."""
    y = frame["__y"].values
    scale = C.CHAR_META[char]["scale"]
    T, _ = C.tolerance_band(char, float(np.mean(y)))
    thr = C.ACCEPTANCE_FRACTION * T
    rows, summary = [], {}
    for name in MODELS:
        met = C.regression_metrics(y, cv["oof"][name])
        fsub = cv["folds"][cv["folds"]["model"] == name]
        rc = C.corrected_rmse(met["rmse"], floor["sigma_noise"])
        seed_rmse = [float(np.sqrt(np.mean((cv["oof_members"][name][k] - y) ** 2)))
                     for k in range(len(C.SEEDS))]
        rows.append(dict(characteristic=char, feature_space=C.FEATURE_SPACE, model=name,
                         rmse=met["rmse"] * scale, rmse_corrected=rc * scale,
                         rmse_seed_min=min(seed_rmse) * scale, rmse_seed_max=max(seed_rmse) * scale,
                         sigma_noise=floor["sigma_noise"] * scale, mae=met["mae"] * scale,
                         sd_response=float(np.std(y, ddof=1)) * scale,
                         bias=met["bias"] * scale,
                         rmse_fold_mean=fsub["rmse"].mean() * scale,
                         rmse_fold_sd=fsub["rmse"].std(ddof=1) * scale,
                         threshold=thr * scale, accepted_observed=bool(met["rmse"] < thr),
                         accepted_corrected=bool(rc < thr), n=met["n"],
                         n_shots=int(frame["__shot"].nunique()),
                         n_features_mean=float(np.mean([len(r["features"])
                                                        for r in cv["fold_results"]]))))
        summary[name] = dict(rmse=met["rmse"], mae=met["mae"], rmse_corrected=rc,
                             rmse_fold_sd=float(fsub["rmse"].std(ddof=1)))
    return pd.DataFrame(rows), summary


def write_report(char, prep, floor, cv, df, fs_final, final_params, out_char):
    scale = C.CHAR_META[char]["scale"]
    unit = C.CHAR_META[char]["report_unit"]
    r = df.iloc[0]
    L = []
    A = L.append
    A("=" * 79)
    A(f"PAPER 7 - MOULD A NESTED CROSS-VALIDATION REPORT  ({char}, "
      f"{C.FEATURE_SPACE} feature space, KAN)")
    A(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    A("=" * 79)
    A("")
    A("1. TARGET PREPROCESSING")
    A(f"   parts {prep['n_before']} -> {prep['n_after']} "
      f"(removed {prep['n_removed']}, {prep['pct_removed']:.2f} %), shots {prep['n_shots_after']}")
    A(f"   Shapiro-Wilk W = {prep['shapiro_W']:.4f}, p = {C._fmt_p(prep['shapiro_p'])} "
      f"(n = {prep['shapiro_n']}) -> {prep['transform']}"
      + (f", lambda = {prep['boxcox_lambda']:.3f}" if prep['transform'] == 'boxcox' else ""))
    A("")
    A("2. NOISE FLOOR (within-shot scatter after removing cavity offsets)")
    A(f"   SD total {floor['sd_total']*scale:.4g} {unit}, sigma_noise "
      f"{floor['sigma_noise']*scale:.4g} {unit}")
    A("")
    A("3. NESTED SHOT-GROUPED CV (outer 4-fold, inner 4-fold grid search), seed ensembles")
    for r in df.itertuples():
        A(f"   {r.model:<5} RMSE {r.rmse:.4g} {unit} (fold SD {r.rmse_fold_sd:.3g}, single seeds "
          f"{r.rmse_seed_min:.4g} to {r.rmse_seed_max:.4g}), noise-corrected {r.rmse_corrected:.4g} {unit}, "
          f"capability limit {r.threshold:.4g}: {'pass' if r.accepted_corrected else 'fail'}")
    A("")
    A("4. FEATURE SELECTION")
    A(f"   selection frequency across {cv['n_outer']} outer folds:")
    for f, c in sorted(cv["selection"].items(), key=lambda kv: -kv[1]):
        A(f"     {f:<28}{c}/{cv['n_outer']}")
    A(f"   deployment set ({fs_final['rule']}): {', '.join(fs_final['selected'])}")
    if fs_final["by_design"]:
        A(f"   retained by design: {', '.join(fs_final['by_design'])}")
    A("")
    A("5. FINAL (DEPLOYMENT) HYPERPARAMETERS")
    for rr in final_params.itertuples():
        A(f"   {rr.model:<5}{rr.params}")
    A("")
    A("6. KAN GRID COVERAGE ON OUTER TEST FOLDS (in-distribution reference)")
    A(f"   mean coverage {np.nanmean(cv['coverage']):.4f}, share of parts with full "
      f"coverage {np.nanmean(cv['coverage'] >= 0.999):.3f}")
    A("=" * 79)
    with open(os.path.join(out_char, f"{char}_MouldA_Report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


# =============================================================================
# ORCHESTRATION
# =============================================================================
def process_characteristic(char, data_dir, out_dir, logger):
    t0 = time.time()
    out_char = os.path.join(out_dir, "MouldA", char)
    models_dir = os.path.join(out_dir, "Models", char)
    os.makedirs(out_char, exist_ok=True)
    logger.info(f"\n{'#' * 79}\n  {char}  ({C.CHAR_META[char]['label']})  -  MOULD A\n{'#' * 79}")
    df, path = C.load_mould_data(data_dir, "A", char)
    logger.info(f"  data: {os.path.basename(path)}  ({len(df)} parts)")
    frame, n_missing = C.engineer_features(df)
    if n_missing:
        logger.info(f"  {n_missing} parts dropped for missing process values")
    frame, prep = C.preprocess_target(frame, logger, "mould A")
    floor = C.noise_floor(frame)
    with open(os.path.join(out_char, f"{char}_Preprocessing.json"), "w") as fh:
        json.dump(dict(preprocessing=prep, noise_floor=floor), fh, indent=2,
                  default=C.json_default)

    cv = nested_cv(frame, char, out_char, logger)
    df_sum, summary = summarise_cv(frame, cv, floor, char)
    df_sum.to_csv(os.path.join(out_char, f"{char}_NestedCV_Summary.csv"), index=False)
    cv["folds"].to_csv(os.path.join(out_char, f"{char}_NestedCV_Folds.csv"), index=False)
    oof = frame[["__shot", "__cav", "__y", "__time"]].copy()
    for name in MODELS:
        oof[f"pred_{name}"] = cv["oof"][name]
        for k in range(len(C.SEEDS)):
            oof[f"pred_{name}_s{k}"] = cv["oof_members"][name][k]
    oof["kan_coverage"] = cv["coverage"]
    oof["kan_coverage_input"] = cv["coverage_input"]
    oof["knn_distance"] = cv["knn"]
    oof.to_csv(os.path.join(out_char, f"{char}_OOF_Predictions.csv"), index=False)
    pd.DataFrame([dict(feature=f, folds=c, share=c / cv["n_outer"])
                  for f, c in cv["selection"].items()]).to_csv(
        os.path.join(out_char, f"{char}_SelectionFrequency.csv"), index=False)

    logger.info("\n  DEPLOYMENT MODEL (full mould A)")
    fs_final, final_params = build_final_models(frame, char, floor, summary, prep,
                                                logger, out_char, models_dir)
    final_params.to_csv(os.path.join(out_char, f"{char}_FinalHyperparameters.csv"), index=False)
    write_report(char, prep, floor, cv, df_sum, fs_final, final_params, out_char)
    unit = C.CHAR_META[char]["report_unit"]
    logger.info(f"\n  {char} finished in {(time.time() - t0) / 60:.1f} min")
    for r in df_sum.itertuples():
        logger.info(f"    {r.model} RMSE {r.rmse:.4g} {unit} (corrected {r.rmse_corrected:.4g}), "
                    f"single seeds {r.rmse_seed_min:.4g} to {r.rmse_seed_max:.4g}")
    return df_sum, floor


def main():
    global DATA_DIR, OUT_DIR, REUSE_PARAMS_FROM
    ap = argparse.ArgumentParser(description="Train and freeze the mould A networks")
    ap.add_argument("--feature-space", default="raw", choices=C.FEATURE_SPACES,
                    help="raw, dimensionless or standardised (default raw)")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out-root", default=OUT_ROOT,
                    help="results root; the feature space becomes a sub-folder")
    ap.add_argument("--chars", nargs="+", default=C.CHARACTERISTICS,
                    choices=C.CHARACTERISTICS)
    ap.add_argument("--threads", type=int, default=1,
                    help="torch threads per process (default 1)")
    ap.add_argument("--reuse-params-from", default=None,
                    help="raw-space output folder whose tuned settings are reused")
    args = ap.parse_args()
    C.set_feature_space(args.feature_space)
    DATA_DIR = args.data_dir
    OUT_DIR = os.path.join(args.out_root, args.feature_space)
    REUSE_PARAMS_FROM = args.reuse_params_from
    if C._TORCH_AVAILABLE:
        C.torch.set_num_threads(args.threads)
    os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)
    tag = "_".join(args.chars)
    logger = C.get_logger("P7Train", os.path.join(OUT_DIR, "logs", f"P7_Train_{tag}.log"))
    logger.info("=" * 79)
    logger.info("PAPER 7 - TRAINING THE MOULD A KAN (nested shot-grouped CV + frozen model)")
    logger.info(f"  data {DATA_DIR}\n  output {OUT_DIR}\n  characteristics {args.chars}"
                f"\n  feature space {C.FEATURE_SPACE} ({len(C.CANDIDATE_FEATURES)} candidates "
                f"+ one-hot cavity label)")
    logger.info(f"  outer {OUTER_FOLDS} x {OUTER_REPEATS}, inner {INNER_FOLDS}")
    logger.info("=" * 79)
    t0 = time.time()
    for ch in args.chars:
        try:
            process_characteristic(ch, DATA_DIR, OUT_DIR, logger)
        except Exception as exc:
            logger.error(f"  {ch} FAILED: {exc}\n{traceback.format_exc()}")
    rows = [pd.read_csv(p) for ch in C.CHARACTERISTICS
            for p in [os.path.join(OUT_DIR, "MouldA", ch, f"{ch}_NestedCV_Summary.csv")]
            if os.path.exists(p)]
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(
            os.path.join(OUT_DIR, "MouldA", "A_NestedCV_Summary.csv"), index=False)
    logger.info(f"\nTotal runtime {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
