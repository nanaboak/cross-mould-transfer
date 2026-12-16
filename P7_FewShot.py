"""
Stage 3: few-shot adaptation of the frozen mould A ensembles.

Feature spaces raw and standardised; budgets of 0, 5, 10 and 20 labelled target
shots (four parts each). The labelled shots are used only for adaptation and
the remaining target shots are the evaluation set.

Methods
  zero-shot   the frozen ensemble (n = 0)
  offset      frozen ensemble plus the mean residual of the labelled parts
  fine-tune   all weights re-trained from the mould A solution with an L2-SP
              penalty (Li et al. 2018); the penalty weight is chosen by
              shot-grouped CV on the labelled parts only
Shot selection
  random      N random draws (main result)
  herding     kernel herding on the unlabelled batch (Chen et al. 2010)
  first       the first n shots in time

The coverage control limit of mould A (Eq. 11) and the batch coverage of each
target are written to FewShot_Gate.csv.

Outputs in <results root>/FewShot/: FewShot_Runs.csv, FewShot_Summary.csv,
FewShot_Gate.csv
"""
import os
import sys
import copy
import zlib
import time
import argparse

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import p7_common as C                                                # noqa: E402
import P7_Test_CrossMould as T                                       # noqa: E402

SPACES = ["raw", "standardised"]
BUDGETS = [0, 5, 10, 20]
N_RANDOM = 10
LAMBDAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]       # L2-SP weights tried
FT_EPOCHS = 150
FT_LR = 1e-3
INNER_FOLDS = 3
N_BOOT = 2000


# =============================================================================
# ADAPTATION
# =============================================================================
def finetune(est, X, y, lam, epochs=FT_EPOCHS, lr=FT_LR, seed=C.RANDOM_STATE):
    """Copy of the network (or of each ensemble member) re-trained on (X, y)
    with the penalty lam * mean((theta - theta_A)^2), Eq. (10). Scalers and
    knot grids stay those of mould A."""
    if isinstance(est, C.EnsembleRegressor):
        return C.EnsembleRegressor([_finetune_one(m, X, y, lam, epochs, lr, seed + k)
                                    for k, m in enumerate(est.members)])
    return _finetune_one(est, X, y, lam, epochs, lr, seed)


def _finetune_one(est, X, y, lam, epochs=FT_EPOCHS, lr=FT_LR, seed=C.RANDOM_STATE):
    torch.manual_seed(seed)
    est2 = copy.deepcopy(est)
    scaler, kan = C.unwrap_pipeline(est2)
    ty = est2.transformer_
    Xs = torch.tensor(scaler.transform(np.asarray(X, float)), dtype=torch.float32)
    ys = torch.tensor(ty.transform(np.asarray(y, float).reshape(-1, 1)).ravel(),
                      dtype=torch.float32)
    net = kan.net_
    params = [p for p in net.parameters()]
    theta0 = [p.detach().clone() for p in params]
    n_par = float(sum(p.numel() for p in params))
    opt = torch.optim.Adam(params, lr=lr)
    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.mean((net(Xs) - ys) ** 2)
        if lam > 0:
            loss = loss + lam * sum(((p - p0) ** 2).sum() for p, p0 in zip(params, theta0)) / n_par
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()
    net.eval()
    return est2


def choose_lambda(est, X, y, shots, seed):
    """L2-SP weight from shot-grouped CV on the labelled parts. For an ensemble
    it is chosen with the first member and used for all members."""
    est = C.ensemble_members(est)[0]
    u = np.unique(shots)
    k = min(INNER_FOLDS, len(u))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(u)
    fold_of = {s: i % k for i, s in enumerate(perm)}
    f = np.array([fold_of[s] for s in shots])
    best, best_lam = np.inf, LAMBDAS[-1]
    for lam in LAMBDAS:
        se = 0.0
        for i in range(k):
            tr, te = f != i, f == i
            m = finetune(est, X[tr], y[tr], lam, seed=seed)
            se += float(np.sum((m.predict(X[te]) - y[te]) ** 2))
        if se < best:
            best, best_lam = se, lam
    return best_lam


# =============================================================================
# SHOT SELECTION
# =============================================================================
def shot_vectors(Xc, shots, order):
    df = pd.DataFrame(Xc)
    df["s"] = shots
    v = df.groupby("s").mean()
    return v.loc[order].values


def herding_order(V, n_max, gamma):
    """Kernel herding: greedy order of shots that keeps the selected set close
    (in MMD) to the whole batch."""
    d2 = ((V[:, None, :] - V[None, :, :]) ** 2).sum(-1)
    K = np.exp(-gamma * d2)
    mu = K.mean(axis=1)
    chosen = []
    acc = np.zeros(len(V))
    for t in range(min(n_max, len(V))):
        score = mu - acc / (t + 1)
        score[chosen] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        acc += K[:, j]
    return chosen


def mmd2_biased(Xa, Xb, gamma):
    def k(a, b):
        return np.exp(-gamma * ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    return float(k(Xa, Xa).mean() + k(Xb, Xb).mean() - 2 * k(Xa, Xb).mean())


# =============================================================================
# ONE CHARACTERISTIC, SPACE AND MOULD
# =============================================================================
def coverage_limit(oof, n_shots):
    """Lower three-sigma limit of the mean coverage of mould A batches of
    n_shots shots (Eq. 11), from a shot bootstrap of the out-of-fold coverage."""
    s = oof.groupby("__shot")["kan_coverage"].agg(["sum", "size"]).values
    rng = np.random.RandomState(C.RANDOM_STATE + 11)
    S = len(s)
    means = np.empty(N_BOOT)
    for b in range(N_BOOT):
        w = np.bincount(rng.randint(0, S, n_shots), minlength=S)
        means[b] = (w @ s[:, 0]) / (w @ s[:, 1])
    mu = float(oof["kan_coverage"].mean())
    return mu, mu - 3.0 * float(np.std(means, ddof=1))


def run_case(ch, space, mould, bundles, oof, src_stats, frame, logger):
    """All budgets, methods and selections for one characteristic, space and
    target mould. bundles and src_stats are keyed by network name."""
    scale = C.CHAR_META[ch]["scale"]
    kb = bundles["KAN"]
    feats = kb["features"]
    X, _ = C.design_matrix(frame, feats)
    y = frame["__y"].values.astype(float)
    shots = frame["__shot"].values
    cav = frame["__cav"].values
    scaler, _ = C.unwrap_pipeline(kb["estimator"])
    Xc = scaler.transform(X)[:, :len(feats)]
    cov, _ = C.kan_grid_coverage(kb["estimator"], X, kb["kan_profile"])
    t = pd.to_datetime(frame["__time"], errors="coerce")
    order = (pd.DataFrame({"s": shots, "t": t}).groupby("s")["t"].min()
             .sort_values(kind="mergesort").index.values)
    n_shots_T = len(order)
    f0 = {m: b["estimator"].predict(X) for m, b in bundles.items()}
    st_all = C.shot_stats(y, f0["KAN"], shots, cav)
    sigma_T = float(np.sqrt(st_all[:, 2].sum() / max(st_all[:, 3].sum(), 1)))
    cov_A, cov_lim = coverage_limit(oof, n_shots_T)
    cov_T = float(np.mean(cov))
    gate_row = dict(characteristic=ch, feature_space=space, mould=mould,
                    coverage_A=cov_A, coverage_limit=cov_lim, coverage_T=cov_T,
                    below_limit=bool(cov_T < cov_lim), n_shots=n_shots_T)
    V = shot_vectors(Xc, shots, order)
    d2 = ((V[:, None, :] - V[None, :, :]) ** 2).sum(-1)
    gam = 1.0 / max(np.median(d2[d2 > 0]), 1e-12)
    herd = [order[i] for i in herding_order(V, max(BUDGETS), gam)]
    rows = []
    rng = np.random.RandomState(zlib.crc32(f'{ch}|{space}|{mould}'.encode()) % (2 ** 31))
    limits = {m: {n: C.transfer_limit(src_stats[m], n_shots_T - n, N_BOOT, seed=C.RANDOM_STATE + 7)
                  for n in BUDGETS} for m in bundles}

    def score(pred, ev, n, model, method, sel, r, lam=np.nan, mmd=np.nan):
        e = pred - y[ev]
        rmse = float(np.sqrt(np.mean(e ** 2)))
        rc = C.corrected_rmse(rmse, sigma_T)
        tl = limits[model][n]
        verdict = C.transfer_verdict(rc, tl["rmse_A_corrected"], tl["limit_corrected"])
        verdict_obs = C.transfer_verdict(rmse, tl["rmse_A"], tl["limit_observed"])
        rows.append(dict(characteristic=ch, feature_space=space, mould=mould, model=model,
                         limit_observed=tl["limit_observed"] * scale,
                         accepted_observed=verdict_obs != "rejected",
                         n_shots=n, method=method, selection=sel, draw=r, rmse=rmse * scale,
                         rmse_corrected=rc * scale, bias=float(np.mean(e)) * scale,
                         sigma_noise=sigma_T * scale, lam=lam, mmd2_selection=mmd,
                         rmse_A=tl["rmse_A"] * scale,
                         rmse_A_corrected=tl["rmse_A_corrected"] * scale,
                         limit=tl["limit_corrected"] * scale,
                         verdict=verdict, accepted=verdict != "rejected",
                         n_eval_shots=int(len(np.unique(shots[ev])))))

    all_ev = np.ones(len(y), bool)
    for m in bundles:
        score(f0[m], all_ev, 0, m, "zero-shot", "none", 0)
    for n in BUDGETS[1:]:
        sels = [("random", r, rng.choice(order, n, replace=False)) for r in range(N_RANDOM)]
        sels += [("herding", 0, np.array(herd[:n])), ("first", 0, order[:n])]
        for sel, r, chosen in sels:
            lab = np.isin(shots, chosen)
            ev = ~lab
            mmd = mmd2_biased(Xc[lab], Xc, gam)
            for m, b in bundles.items():
                est = b["estimator"]
                off = float(np.mean(y[lab] - f0[m][lab]))
                score(f0[m][ev] + off, ev, n, m, "offset", sel, r, mmd=mmd)
                seed = C.RANDOM_STATE + 101 * r + n
                lam = choose_lambda(est, X[lab], y[lab], shots[lab], seed)
                ft = finetune(est, X[lab], y[lab], lam, seed=seed)
                score(ft.predict(X[ev]), ev, n, m, "fine-tune", sel, r, lam=lam, mmd=mmd)
        logger.info(f"      n={n:>2}  done")
    return rows, gate_row


# =============================================================================
# SUMMARIES
# =============================================================================
def summarise(R):
    rnd = R[R.selection.isin(["random", "none"])]
    g = rnd.groupby(["characteristic", "feature_space", "mould", "model", "n_shots", "method"])
    S = g.agg(rmse_med=("rmse", "median"), rmse_q1=("rmse", lambda v: v.quantile(0.25)),
              rmse_q3=("rmse", lambda v: v.quantile(0.75)),
              rmsec_med=("rmse_corrected", "median"),
              rmsec_q1=("rmse_corrected", lambda v: v.quantile(0.25)),
              rmsec_q3=("rmse_corrected", lambda v: v.quantile(0.75)),
              pass_rate=("accepted", "mean"), bias_med=("bias", "median"),
              limit=("limit", "first"), rmse_A_corrected=("rmse_A_corrected", "first"),
              rmse_A=("rmse_A", "first"), limit_observed=("limit_observed", "first"),
              pass_rate_observed=("accepted_observed", "mean"),
              lam_med=("lam", "median"), draws=("rmse", "size")).reset_index()
    S["accepted_median"] = S["rmsec_med"] <= S["limit"]
    S["accepted_median_observed"] = S["rmse_med"] <= S["limit_observed"]
    return S


# =============================================================================
# MAIN
# =============================================================================
def main():
    global N_RANDOM
    ap = argparse.ArgumentParser(description="Few-shot adaptation of the frozen ensembles")
    ap.add_argument("--data-dir", default=T.DATA_DIR)
    ap.add_argument("--results-root", default=T.RESULTS_ROOT)
    ap.add_argument("--spaces", nargs="+", default=SPACES)
    ap.add_argument("--chars", nargs="+", default=C.CHARACTERISTICS)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--tag", default="",
                    help="write FewShot_Runs<tag>.csv only (used by the parallel runner)")
    ap.add_argument("--merge", action="store_true",
                    help="merge the worker files and write the summaries")
    args = ap.parse_args()
    out = os.path.join(args.results_root, "FewShot")
    os.makedirs(out, exist_ok=True)
    if args.merge:
        import glob
        R = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(out, "FewShot_Runs_*.csv")))
                       if not p.endswith("FewShot_Runs.csv")],
                      ignore_index=True)
        G = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(out, "FewShot_Gate_*.csv")))],
                      ignore_index=True)
        G = G.drop_duplicates(["characteristic", "feature_space", "mould"])
        R.to_csv(os.path.join(out, "FewShot_Runs.csv"), index=False)
        G.to_csv(os.path.join(out, "FewShot_Gate.csv"), index=False)
        summarise(R).to_csv(os.path.join(out, "FewShot_Summary.csv"), index=False)
        return
    N_RANDOM = args.draws
    logger = C.get_logger("P7Few", os.path.join(out, f"P7_FewShot{args.tag}.log"))
    torch.set_num_threads(1)
    rows, gates = [], []
    for space in args.spaces:
        C.set_feature_space(space)
        space_dir = os.path.join(args.results_root, space)
        for ch in args.chars:
            t0 = time.time()
            src_all = {m: T.load_source(space_dir, ch, m) for m in C.NETWORKS}
            bundles = {m: v[0] for m, v in src_all.items()}
            oof = src_all["KAN"][2]
            stats = {m: T.source_context(ch, oof, bundles[m], m)["stats"] for m in C.NETWORKS}
            for md in C.TARGET_MOULDS:
                fr, _ = T.load_target(args.data_dir, md, ch, logger)
                logger.info(f"  {space} {ch} {md}")
                r, g = run_case(ch, space, md, bundles, oof, stats, fr["full"], logger)
                rows += r
                gates.append(g)
            logger.info(f"  {space} {ch} finished in {(time.time() - t0) / 60:.1f} min")
    R = pd.DataFrame(rows)
    G = pd.DataFrame(gates)
    R.to_csv(os.path.join(out, f"FewShot_Runs{args.tag}.csv"), index=False)
    G.to_csv(os.path.join(out, f"FewShot_Gate{args.tag}.csv"), index=False)
    if not args.tag:
        summarise(R).to_csv(os.path.join(out, "FewShot_Summary.csv"), index=False)
    logger.info("done")


if __name__ == "__main__":
    main()
