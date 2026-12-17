"""
Shared code of the cross-mould transfer pipeline: data preparation, the KAN and MLP
estimators, KAN grid coverage, statistics and figure style.

"""

import os
import sys
import copy
import logging
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.stats import rankdata

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_percentage_error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _TORCH_AVAILABLE = True
except ImportError:                                    # pragma: no cover
    _TORCH_AVAILABLE = False

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

RANDOM_STATE = 42
# seeds of the five ensemble members
SEEDS = (42, 43, 44, 45, 46)
CAVITY_NUMBERS = [1, 2, 3, 4]

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
# "scale" converts the stored unit to the reported one (gear diameter is stored
# in mm and reported in micrometres). With a one-sided limit the tolerance band
# is taken as 2 (mean of mould A - LSL).
CHAR_META = {
    "MDK": dict(label="Gear diameter", unit="mm", report_unit="µm", scale=1000.0,
                lsl=90.861, usl=91.059, short="Diameter"),
    "Viscosity": dict(label="Solution viscosity", unit="cm³/g",
                      report_unit="cm³/g", scale=1.0, lsl=250.0, usl=None,
                      short="Viscosity"),
    "Tensile": dict(label="Tensile force", unit="N", report_unit="N",
                    scale=1.0, lsl=13000.0, usl=None, short="Tensile"),
}
CHARACTERISTICS = list(CHAR_META)

# mould A is the source, B to D are the targets
MOULDS = ["A", "B", "C", "D"]
TARGET_MOULDS = ["B", "C", "D"]

ACCEPTANCE_FRACTION = 0.10      # capability check: RMSE below 10 % of the band

MODEL_NAMES = ["MLPN", "KAN"]   # networks in the feature-selection consensus
NETWORKS = ["KAN", "MLPN"]
NETWORK_LABEL = {"KAN": "KAN", "MLPN": "MLP"}
SCALE_TARGET_FOR = {"KAN", "MLPN"}

# Candidate process signals. The eight per-cavity pressure channels are replaced
# by two own-cavity features, which leaves 31 candidates.
RAW_PROCESS_FEATURES = [
    "ActTimCycle", "ActTimInjection", "ActTimPlastification",
    "ActVolMaterialCushion", "ActVolSwitchOver", "ActVolPstDecompression",
    "ActPrsSwitchOver", "ActPrsInjectionMax", "ActVolPlasticization",
    "ActTmpFeedZone", "ActTmpNozzleZone", "ActTmpBarrelZone2",
    "ActTmpBarrelZone3", "ActTmpBarrelZone4", "ActTmpBarrelZone5",
    "ActTmpMoldZone1", "ActTmpMoldZone2",
    "ActTmpCoolingUnit1", "ActFlwCoolingUnit1", "ActTmpCoolingUnit2",
    "ActFlwCoolingUnit2", "ActTmpCoolingUnit3", "ActFlwCoolingUnit3",
    "ActTmpCoolingUnit5", "ActFlwCoolingUnit5", "ActTmpCoolingUnit6",
    "ActFlwCoolingUnit6", "ActTmpCoolingUnit7", "ActFlwCoolingUnit7",
]
MAX_COLS = [f"ActPrsCavity{n}Max" for n in CAVITY_NUMBERS]
SW_COLS = [f"ActPrsCavity{n}SwitchOver" for n in CAVITY_NUMBERS]
ENGINEERED = {
    "CavityUniqueSwitchOver": SW_COLS,
    "CavityUniqueMax": MAX_COLS,
}
BASE_CANDIDATES = RAW_PROCESS_FEATURES + list(ENGINEERED)          # 31
ONEHOT_COLS = [f"Cavity_{c}" for c in CAVITY_NUMBERS]

# Feature spaces
#   raw            the 31 signals as logged
#   dimensionless  23 like-unit ratios, computed part by part
#   standardised   the 31 signals as (x - median) / IQR, with the median and IQR
#                  taken from the unlabelled data of the same mould
# The one-hot cavity label is added in every space.
FEATURE_SPACES = ("raw", "dimensionless", "standardised")
STD_SUFFIX = "_std"
_COOL_UNITS = [1, 2, 3, 5, 6, 7]

# name: (definition, meaning). Each group divides two quantities of the same
# unit. Temperatures are converted to kelvin before dividing.
DIMLESS_GROUPS = {
    "Pi_tInj": ("ActTimInjection / ActTimCycle", "injection share of the cycle"),
    "Pi_tPlast": ("ActTimPlastification / ActTimCycle", "plastification share of the cycle"),
    "Pi_pSwInj": ("ActPrsSwitchOver / ActPrsInjectionMax",
                  "switch-over pressure relative to peak injection pressure"),
    "Pi_pCavMax": ("CavityUniqueMax / ActPrsInjectionMax",
                   "own-cavity pressure transmission at peak"),
    "Pi_pCavSw": ("CavityUniqueSwitchOver / ActPrsSwitchOver",
                  "own-cavity pressure transmission at switch-over"),
    "Pi_pCavSwMax": ("CavityUniqueSwitchOver / CavityUniqueMax",
                     "own-cavity pressure built up before switch-over"),
    "Pi_balMax": ("CavityUniqueMax / mean of the four cavity maxima",
                  "filling balance of the own cavity at peak"),
    "Pi_balSw": ("CavityUniqueSwitchOver / mean of the four switch-over pressures",
                 "filling balance of the own cavity at switch-over"),
    "Pi_vSw": ("ActVolSwitchOver / ActVolPlasticization",
               "switch-over position relative to the dose"),
    "Pi_vCush": ("ActVolMaterialCushion / ActVolPlasticization",
                 "melt cushion relative to the dose"),
    "Pi_vCushSw": ("ActVolMaterialCushion / ActVolSwitchOver",
                   "holding-phase compensation relative to the switch-over position"),
    "Pi_vDecomp": ("ActVolPstDecompression / ActVolPlasticization",
                   "screw position after decompression relative to the dose"),
    "Pi_TMould1": ("T(MoldZone1) / T(NozzleZone)", "mould zone 1 to melt temperature"),
    "Pi_TMould2": ("T(MoldZone2) / T(NozzleZone)", "mould zone 2 to melt temperature"),
    "Pi_TFeed": ("T(FeedZone) / T(NozzleZone)", "feed throat to melt temperature"),
    "Pi_TBarrel": ("T(BarrelZone2) / T(BarrelZone5)", "barrel temperature profile"),
    "Pi_TCool": ("median coolant T / T(MoldZone1)", "coolant to mould wall temperature"),
}
for _u in _COOL_UNITS:
    DIMLESS_GROUPS[f"Pi_q{_u}"] = (f"ActFlwCoolingUnit{_u} / total coolant flow",
                                   f"flow share of cooling unit {_u}")
DIMLESS_FEATURES = list(DIMLESS_GROUPS)                               # 23

# own-cavity pressures are kept whenever they pass selection stages 1 and 2
OWN_CAVITY = {
    "raw": ["CavityUniqueSwitchOver", "CavityUniqueMax"],
    "dimensionless": ["Pi_pCavSw", "Pi_pCavMax"],
    "standardised": ["CavityUniqueSwitchOver" + STD_SUFFIX, "CavityUniqueMax" + STD_SUFFIX],
}
FEATURE_SPACE = "raw"
CANDIDATE_FEATURES = list(BASE_CANDIDATES)
OWN_CAVITY_FEATURES = list(OWN_CAVITY["raw"])


def set_feature_space(name):
    """Switch the candidate pool to one of the three feature spaces."""
    global FEATURE_SPACE, CANDIDATE_FEATURES, OWN_CAVITY_FEATURES
    if name not in FEATURE_SPACES:
        raise ValueError(f"unknown feature space {name}")
    FEATURE_SPACE = name
    if name == "dimensionless":
        CANDIDATE_FEATURES = list(DIMLESS_FEATURES)
    elif name == "standardised":
        CANDIDATE_FEATURES = [f + STD_SUFFIX for f in BASE_CANDIDATES]
    else:
        CANDIDATE_FEATURES = list(BASE_CANDIDATES)
    OWN_CAVITY_FEATURES = list(OWN_CAVITY[name])


def raw_name(feature):
    """Unstandardised source column of a candidate (used by the variance filter)."""
    return feature[:-len(STD_SUFFIX)] if feature.endswith(STD_SUFFIX) else feature


SHOT_KEY = "ID_Zk"
CAVITY_COL = "CavityNumber"

# accepted file names per mould
FILE_PATTERNS = {
    "A": ["{c}_TrainingData.csv", "Mold A_{c}_TrainingData.csv", "Mold_A_{c}_TrainingData.csv"],
    "B": ["Mold_B_{c}_TrainingData.csv", "Mold B_{c}_TrainingData.csv"],
    "C": ["Mold_C_{c}_TrainingData.csv", "Mold C_{c}_TrainingData.csv"],
    "D": ["Mold_D_{c}_TrainingData.csv", "Mold D_{c}_TrainingData.csv"],
}

# outlier screen of the response
NORMALITY_ALPHA = 0.05
MAD_THRESHOLD = 3.5
MAD_CONST = 0.6745

# KAN grid coverage
COVERAGE_MIN_OCCUPANCY = 0.005   # share of training activations a trained interval needs
COVERAGE_MIN_COUNT = 2
KNN_K = 10


# =============================================================================
# LOGGING
# =============================================================================
def get_logger(name, log_path=None):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)
    if log_path:
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        logger.addHandler(fh)
    return logger


# =============================================================================
# 2. DATA LOADING AND FEATURE ENGINEERING
# =============================================================================
def find_data_file(data_dir, mould, characteristic):
    for pat in FILE_PATTERNS[mould]:
        p = os.path.join(data_dir, pat.format(c=characteristic))
        if os.path.exists(p):
            return p
    return None


def load_mould_data(data_dir, mould, characteristic):
    path = find_data_file(data_dir, mould, characteristic)
    if path is None:
        raise FileNotFoundError(f"No data file for mould {mould}, {characteristic} "
                                f"in {data_dir}")
    df = pd.read_csv(path)
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df[CAVITY_COL] = pd.to_numeric(df[CAVITY_COL], errors="coerce")
    df = df.dropna(subset=["Value", CAVITY_COL, SHOT_KEY]).reset_index(drop=True)
    df[CAVITY_COL] = df[CAVITY_COL].astype(int)
    return df, path


def _dimensionless(work):
    """The 23 dimensionless groups of DIMLESS_GROUPS, computed part by part."""
    K = lambda c: work[c].values.astype(float) + 273.15              # noqa: E731  (kelvin)
    v = lambda c: work[c].values.astype(float)                       # noqa: E731
    cool_T = np.median(np.column_stack([K(f"ActTmpCoolingUnit{u}") for u in _COOL_UNITS]), axis=1)
    flows = np.column_stack([v(f"ActFlwCoolingUnit{u}") for u in _COOL_UNITS])
    flow_tot = flows.sum(axis=1)
    mean_max = work[MAX_COLS].mean(axis=1).values.astype(float)
    mean_sw = work[SW_COLS].mean(axis=1).values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = {
            "Pi_tInj": v("ActTimInjection") / v("ActTimCycle"),
            "Pi_tPlast": v("ActTimPlastification") / v("ActTimCycle"),
            "Pi_pSwInj": v("ActPrsSwitchOver") / v("ActPrsInjectionMax"),
            "Pi_pCavMax": v("CavityUniqueMax") / v("ActPrsInjectionMax"),
            "Pi_pCavSw": v("CavityUniqueSwitchOver") / v("ActPrsSwitchOver"),
            "Pi_pCavSwMax": v("CavityUniqueSwitchOver") / v("CavityUniqueMax"),
            "Pi_balMax": v("CavityUniqueMax") / mean_max,
            "Pi_balSw": v("CavityUniqueSwitchOver") / mean_sw,
            "Pi_vSw": v("ActVolSwitchOver") / v("ActVolPlasticization"),
            "Pi_vCush": v("ActVolMaterialCushion") / v("ActVolPlasticization"),
            "Pi_vCushSw": v("ActVolMaterialCushion") / v("ActVolSwitchOver"),
            "Pi_vDecomp": v("ActVolPstDecompression") / v("ActVolPlasticization"),
            "Pi_TMould1": K("ActTmpMoldZone1") / K("ActTmpNozzleZone"),
            "Pi_TMould2": K("ActTmpMoldZone2") / K("ActTmpNozzleZone"),
            "Pi_TFeed": K("ActTmpFeedZone") / K("ActTmpNozzleZone"),
            "Pi_TBarrel": K("ActTmpBarrelZone2") / K("ActTmpBarrelZone5"),
            "Pi_TCool": cool_T / K("ActTmpMoldZone1"),
        }
        for j, u in enumerate(_COOL_UNITS):
            d[f"Pi_q{u}"] = flows[:, j] / flow_tot
    return {k: np.where(np.isfinite(a), a, np.nan) for k, a in d.items()}


def robust_scale(x):
    """Median and IQR of x, with the MAD and the SD as fall-backs for a
    near-constant signal (inputs only, labels are never involved)."""
    x = np.asarray(x, float)
    med = float(np.median(x))
    q75, q25 = np.percentile(x, [75, 25])
    s = float(q75 - q25)
    if s <= 0:
        s = float(np.median(np.abs(x - med))) * 1.4826
    if s <= 0:
        s = float(np.std(x))
    return med, (s if s > 0 else 1.0)


def standardise_frame(frame, ref_mask=None):
    """Add the mould-standardised columns (<feature>_std) to a frame of ONE mould.

    The median and IQR of every raw candidate are taken from the rows in
    ref_mask (default all rows of this mould).  Nothing from another mould is
    used.  Returns the frame and the statistics."""
    out = frame.copy()
    ref = out if ref_mask is None else out.loc[np.asarray(ref_mask, bool)]
    stats = {}
    for c in BASE_CANDIDATES:
        med, s = robust_scale(ref[c].values)
        out[c + STD_SUFFIX] = (out[c].values.astype(float) - med) / s
        stats[c] = (med, s)
    return out, stats


# Sensor screen, applied to the inputs of every mould in the same way:
#   1. If a cooling unit logs a temperature below its flow, the two channels were
#      stored in swapped order (90 degC and 6 l/min logged as 6 and 90), so they
#      are swapped back.
#   2. Temperatures above 500 degC are logger placeholders and become missing.
#   3. A cavity sensor whose peak is below 60 % of the median peak of the other
#      three cavities counts as failed. Its readings become missing, so parts of
#      that cavity are dropped; the balance groups use the remaining cavities.
SCREEN_TEMP_MAX = 500.0
SCREEN_CAVITY_RATIO = 0.6


def screen_sensors(work):
    log = {}
    swapped = np.zeros(len(work), bool)
    for u in _COOL_UNITS:
        tc, fc = f"ActTmpCoolingUnit{u}", f"ActFlwCoolingUnit{u}"
        t, f = work[tc].values.astype(float), work[fc].values.astype(float)
        m = np.isfinite(t) & np.isfinite(f) & (t < f)
        if m.any():
            work.loc[m, tc], work.loc[m, fc] = f[m], t[m]
            log[f"cooling_unit{u}_swapped"] = int(m.sum())
        swapped |= m
    log["rows_cooling_swapped"] = int(swapped.sum())
    bad_t = np.zeros(len(work), bool)
    for c in RAW_PROCESS_FEATURES:
        if c.startswith("ActTmp") and not c.startswith("ActTmpCooling"):
            m = work[c].values.astype(float) > SCREEN_TEMP_MAX
            if m.any():
                work.loc[m, c] = np.nan
                log[f"{c}_placeholder"] = int(m.sum())
            bad_t |= m
    log["rows_temperature_placeholder"] = int(bad_t.sum())
    P = work[MAX_COLS].values.astype(float)
    failed = np.zeros_like(P, bool)
    for k in range(P.shape[1]):
        others = np.delete(P, k, axis=1)
        ref = np.nanmedian(others, axis=1)
        failed[:, k] = np.isfinite(ref) & (P[:, k] < SCREEN_CAVITY_RATIO * ref)
    for k, (mc, sc) in enumerate(zip(MAX_COLS, SW_COLS)):
        work.loc[failed[:, k], [mc, sc]] = np.nan
        if failed[:, k].any():
            log[f"cavity{k + 1}_sensor_failed"] = int(failed[:, k].sum())
    own = (work[CAVITY_COL].astype(int) - 1).clip(0, len(CAVITY_NUMBERS) - 1).values
    log["parts_own_cavity_sensor_failed"] = int(failed[np.arange(len(work)), own].sum())
    log["parts_any_cavity_sensor_failed"] = int(failed.any(axis=1).sum())
    return work, log


def engineer_features(df):
    """Model frame with __shot, __cav, __y, __time, the 31 raw candidates, the
    23 dimensionless groups, the one-hot cavity columns and, in the
    standardised space, the 31 standardised columns.

    A row is dropped only when a raw candidate or a dimensionless group is
    missing, so every feature space keeps the same rows."""
    work = df.copy()
    for c in RAW_PROCESS_FEATURES + MAX_COLS + SW_COLS:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work, _ = screen_sensors(work)
    idx = (work[CAVITY_COL].astype(int) - 1).clip(0, len(CAVITY_NUMBERS) - 1).values
    rows = np.arange(len(work))
    for name, src in ENGINEERED.items():
        work[name] = work[src].values[rows, idx]
    for c in CAVITY_NUMBERS:
        work[f"Cavity_{c}"] = (work[CAVITY_COL] == c).astype(float)
    out = pd.DataFrame({"__shot": work[SHOT_KEY].astype(str).values,
                        "__cav": work[CAVITY_COL].values,
                        "__y": work["Value"].values})
    tcol = "DateTime_Zk" if "DateTime_Zk" in work.columns else None
    if tcol:
        t = pd.to_datetime(work[tcol], errors="coerce")
        out["__time"] = t.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("").values
    else:
        out["__time"] = ""
    for c in BASE_CANDIDATES + ONEHOT_COLS:
        out[c] = work[c].values
    for k, a in _dimensionless(work).items():
        out[k] = a
    n0 = len(out)
    out = out.dropna(subset=[c for c in out.columns if c != "__time"]).reset_index(drop=True)
    if FEATURE_SPACE == "standardised":
        out, _ = standardise_frame(out)
    return out, n0 - len(out)


def first_shots_mask(frame, n_shots):
    """Rows that belong to the first n_shots shots of a mould (time order)."""
    t = pd.to_datetime(frame["__time"], errors="coerce")
    order = (frame.assign(_t=t).groupby("__shot")["_t"].min().sort_values(kind="mergesort"))
    keep = set(order.index[:n_shots])
    return frame["__shot"].isin(keep).values


def design_matrix(frame, features):
    """Selected continuous features followed by the four one-hot cavity columns."""
    cols = list(features) + list(ONEHOT_COLS)
    return frame[cols].values.astype(float), cols


# =============================================================================
# 3. TARGET PREPROCESSING  (Shapiro gate -> Box-Cox -> per-cavity MAD)
# =============================================================================
def shapiro_test(y, seed=RANDOM_STATE):
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    sub = y if len(y) <= 5000 else np.random.RandomState(seed).choice(y, 5000, False)
    w, p = sp_stats.shapiro(sub)
    return float(w), float(p), int(len(sub))


def boxcox_fit(y):
    y = np.asarray(y, float)
    shift = 1.0 - float(np.min(y))
    yt, lam = sp_stats.boxcox(y + shift)
    return yt, float(lam), float(shift)


def modified_z_per_cavity(y_t, cav):
    y_t = np.asarray(y_t, float)
    cav = np.asarray(cav)
    z = np.full(len(y_t), np.nan)
    params = {}
    for c in np.unique(cav):
        m = cav == c
        med = float(np.median(y_t[m]))
        mad = float(np.median(np.abs(y_t[m] - med)))
        if mad <= 0:
            sd = float(np.std(y_t[m], ddof=1))
            mad = MAD_CONST * sd if sd > 0 else 1e-12
        z[m] = MAD_CONST * (y_t[m] - med) / mad
        params[int(c)] = dict(median=med, mad=mad, n=int(m.sum()))
    return z, params


def preprocess_target(frame, logger=None, tag=""):
    """Removes response outliers per cavity.

    1. Shapiro-Wilk on the raw response (alpha = 0.05).
    2. Passed  -> MAD modified z-score on the raw scale.
       Rejected -> Box-Cox (minimum shifted to 1) and MAD on that scale.
    3. Modified z per cavity, |z| > 3.5 removes the offending row only.
    Models are always trained and evaluated on the original scale.
    """
    y = frame["__y"].values.astype(float)
    cav = frame["__cav"].values
    w, p, n_sw = shapiro_test(y)
    info = dict(n_before=int(len(y)), shapiro_W=w, shapiro_p=p, shapiro_n=n_sw,
                skew=float(sp_stats.skew(y)), kurtosis=float(sp_stats.kurtosis(y)))
    if p < NORMALITY_ALPHA:
        y_t, lam, shift = boxcox_fit(y)
        info.update(transform="boxcox", boxcox_lambda=lam, boxcox_shift=shift)
        w2, p2, _ = shapiro_test(y_t)
        info.update(shapiro_W_transformed=w2, shapiro_p_transformed=p2)
    else:
        y_t = y.copy()
        info.update(transform="identity", boxcox_lambda=None, boxcox_shift=0.0)
    z, params = modified_z_per_cavity(y_t, cav)
    flag = np.abs(z) > MAD_THRESHOLD
    info.update(mad_params=params, n_removed=int(flag.sum()),
                pct_removed=float(100.0 * flag.mean()),
                removed_values=[float(v) for v in y[flag]])
    clean = frame.loc[~flag].reset_index(drop=True)
    info["n_after"] = int(len(clean))
    info["n_shots_after"] = int(clean["__shot"].nunique())
    if logger:
        logger.info(f"    {tag} Shapiro-Wilk W={w:.4f} p={_fmt_p(p)} -> "
                    f"{'Box-Cox (lambda=%.3f)' % info['boxcox_lambda'] if info['transform']=='boxcox' else 'no transformation'}"
                    f"; MAD |z|>{MAD_THRESHOLD} removed {info['n_removed']} of "
                    f"{info['n_before']} ({info['pct_removed']:.2f} %)")
    return clean, info


# =============================================================================
# 4. NOISE FLOORS
# =============================================================================
def noise_floor(frame):
    """Within-shot noise floor, with and without the cavity offsets removed."""
    y = frame["__y"].values.astype(float)
    shots = frame["__shot"].values
    cav = frame["__cav"].values
    var_total = float(np.var(y, ddof=1))

    def pooled(values):
        g = pd.DataFrame({"v": values, "g": shots}).groupby("g")["v"]
        dev = values - g.transform("mean").values
        size = g.transform("size").values
        keep = size >= 2
        ss = float(np.sum(dev[keep] ** 2))
        dof = int(sum(n - 1 for n in g.size().values if n >= 2))
        return (np.sqrt(ss / dof) if dof else np.nan), dof

    sigma_blind, dof = pooled(y)
    cav_mean = pd.Series(y).groupby(cav).transform("mean").values
    y_adj = y - cav_mean + y.mean()
    sigma_noise, _ = pooled(y_adj)
    offsets = {int(c): float(np.mean(y[cav == c]) - np.mean(y)) for c in np.unique(cav)}
    S = len(np.unique(shots))
    F = ((S - 1) * (sigma_blind ** 2 - sigma_noise ** 2) / sigma_noise ** 2
         if sigma_noise > 0 else np.nan)
    return dict(sd_total=float(np.sqrt(var_total)), var_total=var_total,
                sigma_blind=float(sigma_blind), sigma_noise=float(sigma_noise),
                cavity_offsets=offsets, F_cavity=float(F), n_shots=int(S),
                n_rows=int(len(y)), mean=float(np.mean(y)))


# =============================================================================
# 5. ESTIMATORS
# =============================================================================
if _TORCH_AVAILABLE:

    class _KANLayer(nn.Module):
        """B-spline KAN layer with a SiLU residual branch (Liu et al. 2025)."""

        def __init__(self, n_in, n_out, G=5, k=3):
            super().__init__()
            self.n_in, self.n_out, self.G, self.k = n_in, n_out, G, k
            self.coef = nn.Parameter(torch.randn(n_in, n_out, G + k) * 0.1)
            self.residual_scale = nn.Parameter(torch.ones(n_in, n_out) * 0.1)
            grid_pts = torch.linspace(-1.0, 1.0, G + 1)
            h = grid_pts[1] - grid_pts[0]
            extended = torch.cat([grid_pts[0] - h * torch.arange(k, 0, -1),
                                  grid_pts,
                                  grid_pts[-1] + h * torch.arange(1, k + 1)])
            self.register_buffer("grid", extended)

        def domain(self):
            """Interior knots spanning the trainable spline domain (G+1 points)."""
            return self.grid[self.k: self.k + self.G + 1].detach().cpu().numpy()

        def _b_spline_basis(self, x):
            x = x.clamp(self.grid[self.k].item(), self.grid[-(self.k + 1)].item())
            x_e = x.unsqueeze(-1)
            grid_e = self.grid.view(1, 1, -1)
            B = ((x_e >= grid_e[..., :-1]) & (x_e < grid_e[..., 1:])).float()
            for d in range(1, self.k + 1):
                g0, g1 = self.grid[:-(d + 1)], self.grid[d:-1]
                g2, g3 = self.grid[1:-d], self.grid[d + 1:]
                w1 = (x_e - g0.view(1, 1, -1)) / (g1 - g0).clamp(min=1e-8).view(1, 1, -1)
                w2 = (g3.view(1, 1, -1) - x_e) / (g3 - g2).clamp(min=1e-8).view(1, 1, -1)
                B = w1 * B[..., :-1] + w2 * B[..., 1:]
            return B

        def forward(self, x):
            B = self._b_spline_basis(x)
            spline_out = torch.einsum("bin,ion->bo", B, self.coef)
            residual = torch.einsum("bi,io->bo", torch.nn.functional.silu(x),
                                    self.residual_scale)
            return spline_out + residual

        def update_grid(self, x, margin=0.01):
            with torch.no_grad():
                xc = x.clamp(-1.0, 1.0)
                g_min = max(xc.min().item() - margin, -1.5)
                g_max = min(xc.max().item() + margin, 1.5)
                grid_pts = torch.linspace(g_min, g_max, self.G + 1,
                                          device=self.grid.device)
                h = grid_pts[1] - grid_pts[0]
                extended = torch.cat([
                    grid_pts[0] - h * torch.arange(self.k, 0, -1, device=self.grid.device),
                    grid_pts,
                    grid_pts[-1] + h * torch.arange(1, self.k + 1, device=self.grid.device)])
                self.grid.copy_(extended)

    class _KANNet(nn.Module):
        def __init__(self, width, G=5, k=3):
            super().__init__()
            self.layers = nn.ModuleList([_KANLayer(width[i], width[i + 1], G=G, k=k)
                                         for i in range(len(width) - 1)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x.squeeze(-1)

        def update_all_grids(self, x):
            with torch.no_grad():
                for layer in self.layers:
                    layer.update_grid(x)
                    x = layer(x)

        def layer_inputs(self, x):
            """Activations entering every layer (the arguments of its splines)."""
            acts = []
            with torch.no_grad():
                for layer in self.layers:
                    acts.append(x.detach().cpu().numpy())
                    x = layer(x)
            return acts


def _validation_split(n, groups, seed, share=0.10):
    """Indices of the training and early-stopping parts.  With shot groups the
    early-stopping set holds whole shots, so that the four parts of a shot never
    sit on both sides (they share one machine state)."""
    g = torch.Generator().manual_seed(int(seed))
    if groups is None:
        n_val = max(5, int(share * n))
        idx = torch.randperm(n, generator=g)
        return idx[:n - n_val], idx[n - n_val:]
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    perm = uniq[torch.randperm(len(uniq), generator=g).numpy()]
    n_val = max(2, int(round(share * len(uniq))))
    va = np.isin(groups, perm[:n_val])
    idx = np.arange(n)
    return torch.tensor(idx[~va]), torch.tensor(idx[va])


def _train_network(est, net, X, y, groups=None, grid_update=False):
    """Training protocol shared by the KAN and the MLP: AdamW, cosine decay,
    mini-batches of 32, gradient clipping and early stopping on withheld shots."""
    dev = torch.device("cpu")
    X_t = torch.tensor(np.asarray(X, dtype=np.float32), device=dev)
    y_t = torch.tensor(np.asarray(y, dtype=np.float32), device=dev)
    opt = optim.AdamW(net.parameters(), lr=est.lr, weight_decay=est.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=est.max_iter, eta_min=est.lr * 1e-3)
    loss_fn = nn.MSELoss()
    tr_idx, va_idx = _validation_split(len(X_t), groups, est.random_state)
    X_tr, y_tr, X_va, y_va = X_t[tr_idx], y_t[tr_idx], X_t[va_idx], y_t[va_idx]
    best, no_improve, best_state = float("inf"), 0, None
    est.grid_updated_ = False
    est.epochs_run_ = 0
    for epoch in range(est.max_iter):
        net.train()
        perm = torch.randperm(len(X_tr))
        for s in range(0, len(X_tr), est.batch_size):
            b = perm[s:s + est.batch_size]
            opt.zero_grad()
            loss = loss_fn(net(X_tr[b]), y_tr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            opt.step()
        sched.step()
        if grid_update and epoch == est.grid_update_epoch:
            net.update_all_grids(X_tr)
            est.grid_updated_ = True
            # Only states with the re-placed knots may be restored as the best
            # state, so the deployed network keeps its updated grid.
            best, no_improve, best_state = float("inf"), 0, None
        net.eval()
        with torch.no_grad():
            val = loss_fn(net(X_va), y_va).item()
        est.epochs_run_ = epoch + 1
        if val < best - 1e-9:
            best, no_improve = val, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            no_improve += 1
            # No early stop before the grid update has happened.
            hold = grid_update and epoch < est.grid_update_epoch
            if no_improve >= est.patience and not hold:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    est.best_val_loss_ = float(best)
    return net


class KANRegressor(BaseEstimator, RegressorMixin):
    """Kolmogorov-Arnold network with learnable B-splines on the edges."""

    def __init__(self, hidden_dims=(16, 8), n_grid=5, k=3, lr=5e-3, max_iter=200,
                 batch_size=32, weight_decay=1e-4, patience=20,
                 grid_update_epoch=50, random_state=RANDOM_STATE):
        self.hidden_dims = hidden_dims
        self.n_grid = n_grid
        self.k = k
        self.lr = lr
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.patience = patience
        self.grid_update_epoch = grid_update_epoch
        self.random_state = random_state

    def fit(self, X, y, groups=None):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for KAN.")
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        n_features = np.asarray(X).shape[1]
        self.net_ = _KANNet([n_features] + list(self.hidden_dims) + [1],
                            G=self.n_grid, k=self.k)
        _train_network(self, self.net_, X, y, groups, grid_update=True)
        self.n_features_in_ = n_features
        self.is_fitted_ = True
        return self

    def predict(self, X):
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.tensor(np.asarray(X, dtype=np.float32))).numpy().ravel()
        if not np.all(np.isfinite(out)):
            good = out[np.isfinite(out)]
            out = np.where(np.isfinite(out), out, float(good.mean()) if len(good) else 0.0)
        return out

    def n_parameters(self):
        return int(sum(p.numel() for p in self.net_.parameters()))


if _TORCH_AVAILABLE:

    class _MLPNet(nn.Module):
        """Fully connected network with SiLU activations."""

        def __init__(self, width):
            super().__init__()
            layers = []
            for i in range(len(width) - 1):
                layers.append(nn.Linear(width[i], width[i + 1]))
                if i < len(width) - 2:
                    layers.append(nn.SiLU())
            self.body = nn.Sequential(*layers)

        def forward(self, x):
            return self.body(x).squeeze(-1)


class MLPNetRegressor(KANRegressor):
    """MLP trained with the same protocol as the KAN."""

    def __init__(self, hidden_dims=(32, 16), lr=5e-3, max_iter=200, batch_size=32,
                 weight_decay=1e-4, patience=20, random_state=RANDOM_STATE):
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.patience = patience
        self.random_state = random_state

    def fit(self, X, y, groups=None):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        n_features = np.asarray(X).shape[1]
        self.net_ = _MLPNet([n_features] + list(self.hidden_dims) + [1])
        _train_network(self, self.net_, X, y, groups, grid_update=False)
        self.n_features_in_ = n_features
        self.is_fitted_ = True
        return self


class EnsembleRegressor(BaseEstimator, RegressorMixin):
    """Mean of networks that differ only in their random seed."""

    def __init__(self, members=None):
        self.members = members

    def predict(self, X):
        return np.mean(self.predict_members(X), axis=0)

    def predict_members(self, X):
        return np.vstack([m.predict(X) for m in self.members])

    def n_parameters(self):
        return int(sum(unwrap_pipeline(m)[1].n_parameters() for m in self.members))


def fit_network(name, params, X, y, groups=None, seed=RANDOM_STATE):
    """One network (KAN or MLPN) inside its scaling pipeline."""
    p = dict(params or {})
    p["random_state"] = int(seed)
    est = build_estimator(name, p)
    est.fit(X, y, model__groups=None if groups is None else np.asarray(groups))
    return est


def fit_ensemble(name, params, X, y, groups=None, seeds=SEEDS):
    """Seed ensemble of one network type."""
    return EnsembleRegressor([fit_network(name, params, X, y, groups, s) for s in seeds])


def ensemble_members(est):
    return list(est.members) if isinstance(est, EnsembleRegressor) else [est]


def create_base_model(name, params=None):
    """Default network settings, updated with params."""
    params = dict(params or {})
    if name == "MLPN":
        base = dict(hidden_dims=(32, 16), lr=5e-3, max_iter=200, batch_size=32,
                    weight_decay=1e-4, patience=20, random_state=RANDOM_STATE)
        base.update(params)
        return MLPNetRegressor(**base)
    if name == "KAN":
        base = dict(hidden_dims=(16, 8), n_grid=5, k=3, lr=5e-3, max_iter=200,
                    batch_size=32, weight_decay=1e-4, patience=20,
                    grid_update_epoch=50, random_state=RANDOM_STATE)
        base.update(params)
        return KANRegressor(**base)
    raise ValueError(f"Unknown model '{name}'")


def build_estimator(name, params=None):
    """MinMax-scaled pipeline; the networks also learn a MinMax-scaled target."""
    est = Pipeline([("scaler", MinMaxScaler()), ("model", create_base_model(name, params))])
    if name in SCALE_TARGET_FOR:
        est = TransformedTargetRegressor(regressor=est, transformer=MinMaxScaler())
    return est


def unwrap_pipeline(est):
    """Return the fitted (scaler, model) pair whatever the wrapper."""
    if isinstance(est, EnsembleRegressor):
        est = est.members[0]          # all members share the scalers of mould A
    pipe = est.regressor_ if isinstance(est, TransformedTargetRegressor) else est
    return pipe.named_steps["scaler"], pipe.named_steps["model"]


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    e = y_pred - y_true
    return dict(n=int(len(y_true)),
                rmse=float(np.sqrt(np.mean(e ** 2))),
                mae=float(np.mean(np.abs(e))),
                mape=float(mean_absolute_percentage_error(y_true, y_pred) * 100),
                bias=float(np.mean(e)),
                sd_error=float(np.std(e, ddof=1)) if len(e) > 1 else np.nan)


def grouped_splits(groups, n_splits=4, n_repeats=1, seed=RANDOM_STATE):
    """Shot-grouped K-fold: every part of a shot falls into the same fold."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_all = np.arange(len(groups))
    k = int(max(2, min(n_splits, len(uniq))))
    out = []
    for r in range(n_repeats):
        rng = np.random.RandomState(seed + 1000 * r)
        sh = uniq.copy()
        rng.shuffle(sh)
        for f, chunk in enumerate(np.array_split(sh, k)):
            test = np.isin(groups, chunk)
            out.append((r, f, idx_all[~test], idx_all[test]))
    return out


# =============================================================================
# 6. KAN GRID COVERAGE AND THE kNN APPLICABILITY-DOMAIN BASELINE
# =============================================================================
def _kan_grid_profile_single(estimator, X_train, n_continuous):
    """Grid occupancy of one KAN from its training activations.

    Each spline argument gets G interior bins plus one bin on each side of the
    knot domain. A bin is trained when it holds at least COVERAGE_MIN_OCCUPANCY
    of the training activations (and COVERAGE_MIN_COUNT of them). The training
    range of every argument is stored too. The one-hot cavity inputs are left
    out.
    """
    scaler, kan = unwrap_pipeline(estimator)
    Xs = scaler.transform(np.asarray(X_train, float))
    acts = kan.net_.layer_inputs(torch.tensor(Xs, dtype=torch.float32))
    profile = []
    n = Xs.shape[0]
    need = max(COVERAGE_MIN_COUNT, COVERAGE_MIN_OCCUPANCY * n)
    for l, (layer, a) in enumerate(zip(kan.net_.layers, acts)):
        knots = layer.domain()
        dims = list(range(n_continuous)) if l == 0 else list(range(a.shape[1]))
        edges = np.concatenate([[-np.inf], knots, [np.inf]])
        occ = np.zeros((len(dims), len(edges) - 1), dtype=bool)
        lo = np.zeros(len(dims))
        hi = np.zeros(len(dims))
        for j, i in enumerate(dims):
            counts, _ = np.histogram(a[:, i], bins=edges)
            occ[j] = counts >= need
            lo[j], hi[j] = float(np.min(a[:, i])), float(np.max(a[:, i]))
        profile.append(dict(layer=l, knots=knots, dims=dims, occupied=occ,
                            train_min=lo, train_max=hi))
    return profile


def _kan_grid_coverage_single(estimator, X, profile):
    """Coverage of each sample, in [0, 1].

    An argument counts as covered when it lies inside its training range and in
    a trained bin. The covered share is computed per layer and then averaged
    over the layers (Eq. 8). The input-layer share is returned as well.
    """
    scaler, kan = unwrap_pipeline(estimator)
    Xs = scaler.transform(np.asarray(X, float))
    acts = kan.net_.layer_inputs(torch.tensor(Xs, dtype=torch.float32))
    per_layer = []
    for prof, a in zip(profile, acts):
        knots, occ = prof["knots"], prof["occupied"]
        edges = np.concatenate([[-np.inf], knots, [np.inf]])
        cov = np.zeros((a.shape[0], len(prof["dims"])))
        for j, i in enumerate(prof["dims"]):
            v = a[:, i]
            in_range = (v >= prof["train_min"][j]) & (v <= prof["train_max"][j])
            b = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)
            cov[:, j] = in_range & occ[j][b]
        per_layer.append(cov.mean(axis=1))
    per_layer = np.vstack(per_layer)
    return per_layer.mean(axis=0), per_layer[0]


def kan_grid_profile(estimator, X_train, n_continuous):
    """Grid occupancy of every member network of a KAN ensemble."""
    return [_kan_grid_profile_single(m, X_train, n_continuous) for m in ensemble_members(estimator)]


def kan_grid_coverage(estimator, X, profile):
    """Coverage of a KAN ensemble, averaged over its members. Returns the
    coverage and its input-layer variant."""
    members = ensemble_members(estimator)
    if isinstance(profile, list) and profile and isinstance(profile[0], dict):
        profile = [profile]                     # profile of a single network
    res = [_kan_grid_coverage_single(m, X, pr) for m, pr in zip(members, profile)]
    return np.mean([r[0] for r in res], axis=0), np.mean([r[1] for r in res], axis=0)


class KNNApplicability:
    """Baseline novelty score: mean distance to the k nearest training rows in
    the min-max scaled continuous inputs."""

    def __init__(self, k=KNN_K):
        self.k = k

    def fit(self, X_cont):
        from sklearn.neighbors import NearestNeighbors
        self.scaler_ = MinMaxScaler().fit(X_cont)
        Z = self.scaler_.transform(X_cont)
        self.nn_ = NearestNeighbors(n_neighbors=self.k + 1).fit(Z)
        return self

    def score(self, X_cont):
        d, _ = self.nn_.kneighbors(self.scaler_.transform(X_cont), n_neighbors=self.k)
        return d.mean(axis=1)


# =============================================================================
# 7. STATISTICS
# =============================================================================
def _fmt_p(p):
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# noise-corrected error and shot bootstrap
def shot_stats(y, pred, shots, cav):
    """Per-shot sums for the error (sse, n) and the noise floor (ss, dof).

    The noise floor is the within-shot scatter after removing the cavity
    offsets. Bootstrapping rows of this array resamples whole shots."""
    y = np.asarray(y, float)
    e2 = (np.asarray(pred, float) - y) ** 2
    cav_mean = pd.Series(y).groupby(np.asarray(cav)).transform("mean").values
    y_adj = y - cav_mean + y.mean()
    df = pd.DataFrame({"g": np.asarray(shots), "e2": e2, "ya": y_adj})
    g = df.groupby("g", sort=False)
    dev2 = (df["ya"] - g["ya"].transform("mean")) ** 2
    df["dev2"] = dev2
    agg = df.groupby("g", sort=False).agg(sse=("e2", "sum"), n=("e2", "size"),
                                          ss=("dev2", "sum"))
    agg["dof"] = np.maximum(agg["n"] - 1, 0)
    agg.loc[agg["n"] < 2, "ss"] = 0.0
    return agg[["sse", "n", "ss", "dof"]].values.astype(float)


def corrected_rmse(rmse, sigma):
    """sqrt(max(RMSE^2 - sigma_noise^2, 0))"""
    return float(np.sqrt(max(rmse ** 2 - sigma ** 2, 0.0)))


def bootstrap_shot_stats(stats, n_boot=2000, seed=RANDOM_STATE, n_draw=None):
    """Bootstrap RMSE and sigma_noise over shots. n_draw sets the batch size
    (default: all shots). Returns (rmse_b, sigma_b)."""
    rng = np.random.RandomState(seed)
    S = len(stats)
    k = S if n_draw is None else int(n_draw)
    W = np.zeros((n_boot, S))
    for b in range(n_boot):
        W[b] = np.bincount(rng.randint(0, S, k), minlength=S)
    sse, n, ss, dof = (W @ stats[:, j] for j in range(4))
    rmse_b = np.sqrt(sse / np.maximum(n, 1))
    sigma_b = np.sqrt(ss / np.maximum(dof, 1))
    return rmse_b, sigma_b


# Transfer limit (Eq. 6). Mould A batches with as many shots as the target batch
# are drawn from the out-of-fold predictions; their SD s_A(n_T) gives the limit
# RMSE_A + 3 s_A(n_T).
TRANSFER_K = 3.0
TRANSFER_LABELS = {"no_loss": "no loss", "acceptable": "acceptable",
                   "rejected": "not accepted"}


def transfer_limit(stats_A, n_target_shots, n_boot=2000, seed=RANDOM_STATE):
    """Reference RMSE of mould A (observed and corrected), their SD over
    batches of n_target_shots shots and the two three-sigma limits."""
    sse, n, ss, dof = (stats_A[:, j].sum() for j in range(4))
    rmse_A = float(np.sqrt(sse / max(n, 1)))
    sig_A = float(np.sqrt(ss / max(dof, 1)))
    corr_A = corrected_rmse(rmse_A, sig_A)
    rb, sb = bootstrap_shot_stats(stats_A, n_boot, seed, n_draw=n_target_shots)
    cb = np.sqrt(np.maximum(rb ** 2 - sb ** 2, 0.0))
    s_obs, s_cor = float(np.std(rb, ddof=1)), float(np.std(cb, ddof=1))
    return dict(rmse_A=rmse_A, rmse_A_corrected=corr_A, sd_observed=s_obs,
                sd_corrected=s_cor, limit_observed=rmse_A + TRANSFER_K * s_obs,
                limit_corrected=corr_A + TRANSFER_K * s_cor)


def transfer_verdict(value, reference, limit):
    if value <= reference:
        return "no_loss"
    if value <= limit:
        return "acceptable"
    return "rejected"


def ci(a, level=0.95):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return (np.nan, np.nan)
    lo = (1 - level) / 2
    return (float(np.quantile(a, lo)), float(np.quantile(a, 1 - lo)))


# maximum mean discrepancy
MMD_MAX = 2.0                     # largest MMD^2 of an RBF kernel


def _subsample(X, max_n, rng):
    X = np.asarray(X, float)
    return X[rng.choice(len(X), max_n, replace=False)] if len(X) > max_n else X


def median_sq_distance(samples, max_n=600, seed=RANDOM_STATE):
    """Median squared pairwise distance of the pooled samples (median heuristic)."""
    rng = np.random.RandomState(seed)
    Z = np.vstack([_subsample(S, max_n, rng) for S in samples])
    d2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    return float(np.median(d2[np.triu_indices(len(Z), 1)]))


def mmd2(X, Y, gamma, n_perm=0, max_n=600, seed=RANDOM_STATE):
    """Unbiased MMD^2 with the RBF kernel exp(-gamma d^2) (Gretton et al. 2012)
    and an optional permutation p-value.  Inputs must share one scaling."""
    rng = np.random.RandomState(seed)
    X = _subsample(X, max_n, rng)
    Y = _subsample(Y, max_n, rng)
    Z = np.vstack([X, Y])
    d2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    K = np.exp(-gamma * d2)
    nx = len(X)

    def stat(ix, iy):
        Kxx = K[np.ix_(ix, ix)]
        Kyy = K[np.ix_(iy, iy)]
        m, n = len(ix), len(iy)
        return ((Kxx.sum() - np.trace(Kxx)) / (m * (m - 1))
                + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
                - 2.0 * K[np.ix_(ix, iy)].mean())

    ix, iy = np.arange(nx), np.arange(nx, len(Z))
    obs = float(stat(ix, iy))
    if n_perm <= 0:
        return obs, np.nan
    count = sum(stat(pp[:nx], pp[nx:]) >= obs
                for pp in (rng.permutation(len(Z)) for _ in range(n_perm)))
    return obs, float((count + 1) / (n_perm + 1))


def choose_gamma(reference, targets, max_n=600, limit=0.5 * MMD_MAX):
    """Median-heuristic bandwidth, doubled until no target exceeds half the
    MMD^2 maximum (keeps the distances from saturating). Returns gamma and the
    multiplier."""
    med = median_sq_distance([reference] + list(targets), max_n=max_n)
    med = med if med > 0 else 1.0
    for mult in (1, 2, 4, 8, 16, 32):
        gamma = 1.0 / (med * mult ** 2)
        if all(mmd2(reference, T, gamma, max_n=max_n)[0] <= limit for T in targets):
            return gamma, mult
    return gamma, mult


def spearman_ci(x, y, n_boot=2000, seed=RANDOM_STATE):
    """Spearman rho with a percentile bootstrap interval over the points."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return dict(rho=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=int(len(x)))
    rho, p = sp_stats.spearmanr(x, y)
    rng = np.random.RandomState(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.randint(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            bs.append(sp_stats.spearmanr(x[i], y[i])[0])
    lo, hi = ci(bs)
    return dict(rho=float(rho), lo=lo, hi=hi, p=float(p), n=int(len(x)))


def auroc(scores, labels):
    """Area under the ROC curve (Mann-Whitney form); higher score = more risk."""
    s = np.asarray(scores, float)
    l = np.asarray(labels, bool)
    if l.sum() == 0 or (~l).sum() == 0:
        return np.nan
    r = rankdata(s)
    n1, n0 = l.sum(), (~l).sum()
    return float((r[l].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# =============================================================================
# 8. FIGURE STYLE
# =============================================================================
DOUBLE_COL_IN = 7.48             # 190 mm
FIGURE_FORMATS = ["png", "pdf"]

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
    "grid.linewidth": 0.6,
    "legend.fontsize": 7.5,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.75",
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "lines.linewidth": 1.2,
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.linewidth": 0.8,
}
matplotlib.rcParams.update(STYLE)


def save_fig(fig, folder, stem, logger=None):
    os.makedirs(folder, exist_ok=True)
    first = None
    for ext in FIGURE_FORMATS:
        p = os.path.join(folder, f"{stem}.{ext}")
        fig.savefig(p, dpi=300 if ext == "png" else None)
        first = first or p
    plt.close(fig)
    if logger:
        logger.info(f"    figure: {os.path.basename(first)}")
    return first


def tolerance_band(characteristic, mu_source):
    meta = CHAR_META[characteristic]
    if meta["usl"] is not None and meta["lsl"] is not None:
        return float(meta["usl"] - meta["lsl"]), "two-sided (USL - LSL)"
    return float(2.0 * (mu_source - meta["lsl"])), "one-sided, 2 (mean_A - LSL)"


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)
