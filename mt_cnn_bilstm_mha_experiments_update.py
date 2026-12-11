"""
=======================================================================
MT-CNN-BiLSTM-MHA: MULTI-SEED EXPERIMENTS FOR THE IFS REVISION
Joint household load forecasting and consumption-level classification
=======================================================================

This script replaces the single-run training script. It keeps the model,
features, split and loss of the paper, and adds what the review asked for.

Review item -> what this script does
-------------------------------------
S1  Every model is trained with 5 seeds (42-46). Tables report mean +/- SD.
    Diebold-Mariano tests (regression) and McNemar tests plus a moving-block
    bootstrap CI of the macro-F1 difference (classification) compare every
    model with the proposed model, seed by seed.
S2  The four deep baselines (GRU, BiLSTM, attention-only, CNN-LSTM) use the
    same windows, features, split, optimiser, loss, early stopping and
    learning-rate search (--tune) as the proposed model. R2 is reported for
    every model.
S3  New baselines: seasonal naive (same time yesterday / last week),
    gradient-boosted trees with lag features (LightGBM, or scikit-learn
    HistGradientBoosting if LightGBM is missing) for regression AND direct
    classification, N-BEATS (generic), a PatchTST-style patch Transformer,
    and "regression + thresholds" classification.
S4  Ablations share one builder and one protocol (single-task regression,
    single-task classification, no CNN, no attention block). The script
    checks that every layer is trainable and logs the protocol per run.
S5  The main checkpoint is chosen on the combined validation loss. The
    best-classification and best-regression checkpoints are evaluated too.
    Early-stopping patience is 20 (configurable). --groups lambda runs the
    lambda_r sensitivity sweep (0.1 to 0.9 in steps of 0.2).
S6  --horizons sets 1, 4, 24 or 96 steps ahead (15 min, 1 h, 6 h, 24 h).
    Ablation "no_same_time_elec" removes the 8 same-time electrical inputs
    and adds the current active power P(t) instead.
S7  SHAP for BOTH heads, with 200 training windows as background and 600
    class-stratified test windows (seed 42, horizon 1). The classification
    attention-pooling weights are compared with SHAP (Spearman rho).
S9  Thresholds (kW, from the training split only) and class counts per split
    are saved. Macro-F1, per-class recall and confusion matrices in counts
    and percentages are reported.
R3  R2 for every model.  R7  Layer-by-layer parameter table.
    Training time per epoch and inference time per window are logged.
L8  Exact library versions are saved to environment.json.
F1-F8 Figures at 300 dpi (PNG) plus vector PDF, sized for 85 mm or 175 mm
    columns, 8 pt fonts, readable feature names, checkpoint epoch marked,
    confusion matrix with counts and percentages, 3-day forecast window
    with residuals.

USAGE (Python 3.7+, TensorFlow 2.10)
------------------------------------
  # 1. Smoke test (small data, 2 epochs, 2 seeds) - run this first:
  python mt_cnn_bilstm_mha_experiments.py --quick

  # 2. Main results, Table 5/6 (horizon 15 min):
  python mt_cnn_bilstm_mha_experiments.py --groups main deep_baselines ablation

  # 3. Multi-step horizons for the main models:
  python mt_cnn_bilstm_mha_experiments.py --groups main --horizons 4 24 96

  # 4. Loss-weight sensitivity:
  python mt_cnn_bilstm_mha_experiments.py --groups lambda

  # 5. Rebuild tables/figures/tests from saved runs only:
  python mt_cnn_bilstm_mha_experiments.py --summarize-only

Runs are saved one by one and skipped if already finished, so the script
can be stopped and restarted, or split over several machines that share
the output folder.

SPEED (what makes this version faster than the original script)
  1. Batch size 256 instead of 32: ~380 instead of ~3,000 steps per
     epoch, and the GPU is far better used. The learning rate is scaled
     with the square root of the batch size (1e-4 -> 2.8e-4) unless you
     set --lr or use --tune. Use --batch-size 32 to reproduce the paper's
     original setting. Report the batch size you use in Section 3.5.
  2. The data arrays are pinned to CPU memory. Before, they could sit on
     the GPU and be copied back to the CPU input pipeline on every batch.
  3. Several training steps run per Python call (steps_per_execution).
  4. Optional --mixed-precision (float16 maths, float32 outputs). It helps
     most on RTX cards; on a GTX 1650 the gain is smaller, so test it.
  5. The script stops with a clear message if TensorFlow cannot see the
     GPU (CPU training is 10-50x slower). Use --allow-cpu to override.
  6. After the first epoch it prints the time per epoch and an estimate
     for the whole run.
  7. Learning-rate tuning (--tune) uses 15 epochs per candidate, not 30.

RUNTIME: the original single run took ~7 h on a GTX 1650 (150 epochs,
Python generator). This version feeds windows with tf.data and stops after
20 epochs without improvement, so one deep run should take roughly 1-3 h
on that GPU. 5 seeds x 15 deep models at one horizon is still several days:
use the groups and --models to split the work.
=======================================================================
"""

import os
import sys
import json
import time
import math
import random
import argparse
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, roc_auc_score, roc_curve)
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# TensorFlow is only needed for the deep models. Without it, the naive,
# tree-based, statistics and summary parts still run.
FORCE_CPU = False
if FORCE_CPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers, callbacks
except ImportError:
    tf = None


# =====================================================================
# 1. CONFIGURATION
# =====================================================================

DATA_FILE = "household_power_consumption.txt"
OUTPUT_DIR = Path("ifs_revision_results")

SEEDS = [42, 43, 44, 45, 46]
RESAMPLE_RULE = "15min"
SEQ_LENGTH = 96                     # 96 x 15 min = 24 h look-back
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15

EPOCHS = 150
EARLY_STOP_PATIENCE = 20            # was 100 (S5); 150 epochs is the cap
LR_PATIENCE = 5
BATCH_SIZE = 256                    # was 32; see SPEED below
BASE_BATCH, BASE_LR = 32, 1e-4      # the paper's original setting
LEARNING_RATE = None                # None = BASE_LR * sqrt(BATCH_SIZE / 32); --tune overrides
STEPS_PER_EXECUTION = 32            # GPU steps per Python call (less overhead)
MIXED_PRECISION = False             # --mixed-precision: float16 compute, float32 outputs
TUNE_LRS = [1e-3, 3e-4, 1e-4]       # same search budget for every deep model
TUNE_EPOCHS = 15
DROPOUT = 0.30
L2_REG = 1e-4
LAMBDA_R, LAMBDA_C = 0.30, 0.70
LAMBDA_SWEEP = [0.1, 0.3, 0.5, 0.7, 0.9]   # lambda_r; lambda_c = 1 - lambda_r
FOCAL_GAMMA = 1.5
DETERMINISTIC_OPS = False           # True = bit-exact GPU runs, but slower

N_CLASSES = 3
CLASS_NAMES = ["Low", "Medium", "High"]
TARGET = "Global_active_power"
TARGET_NAME = "Active power"

SHAP_SEED = 42
SHAP_HORIZON = 1
SHAP_BACKGROUND = 200               # training windows
SHAP_PER_CLASS = 200                # test windows per class (600 in total)

BOOTSTRAP_REPS = 1000
BOOTSTRAP_BLOCK = 96                # one day, keeps autocorrelation

# Figure sizes for Sage two-column print: 85 mm and 175 mm.
COL1, COL2 = 85 / 25.4, 175 / 25.4
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})

ELECTRICAL = ["Global_reactive_power", "Voltage", "Global_intensity",
              "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
              "intensity_voltage", "reactive_apparent_ratio"]

LAG_MAP = {"lag_15min": 1, "lag_30min": 2, "lag_45min": 3, "lag_1h": 4,
           "lag_2h": 8, "lag_3h": 12, "lag_6h": 24, "lag_12h": 48,
           "lag_1d": 96, "lag_2d": 192, "lag_1week": 672}
ROLL_MAP = {"30min": 2, "1h": 4, "2h": 8, "3h": 12, "6h": 24, "12h": 48, "1d": 96}


def feature_columns():
    cols = ["hour", "minute", "day_of_week", "day_of_month", "month", "quarter",
            "week_of_year", "is_weekend", "is_morning", "is_afternoon",
            "is_evening", "is_night", "is_peak_hour",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
    cols += list(LAG_MAP)
    for label in ROLL_MAP:
        cols += ["rolling_%s_%s" % (label, s) for s in ("mean", "std", "min", "max")]
    cols += ELECTRICAL
    return cols                     # 66 features, as in the paper


def feature_set(name):
    full = feature_columns()
    if name == "full":
        return full
    if name == "no_same_time_elec":
        # S6: drop the 8 same-time electrical inputs, add P(t) itself so the
        # model still sees what persistence sees.
        return [c for c in full if c not in ELECTRICAL] + [TARGET]
    raise ValueError(name)


def readable(name):
    """Readable feature names for figures (F5)."""
    fixed = {
        "Global_intensity": "Current intensity", "Global_reactive_power": "Reactive power",
        "Voltage": "Voltage", "Sub_metering_1": "Sub-meter 1 (kitchen)",
        "Sub_metering_2": "Sub-meter 2 (laundry)",
        "Sub_metering_3": "Sub-meter 3 (water heater, AC)",
        "intensity_voltage": "Current x voltage", "reactive_apparent_ratio": "Reactive/apparent ratio",
        TARGET: "Active power P(t)", "is_peak_hour": "Peak-hour flag",
        "is_weekend": "Weekend flag", "day_of_week": "Day of week",
        "day_of_month": "Day of month", "week_of_year": "Week of year",
    }
    if name in fixed:
        return fixed[name]
    if name.startswith("lag_"):
        return "Load %s earlier" % name[4:].replace("min", " min").replace("week", " week")
    if name.startswith("rolling_"):
        _, win, stat = name.split("_")
        return "Rolling %s, %s" % ({"std": "SD"}.get(stat, stat), win)
    return name.replace("_", " ").capitalize()


def section(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78, flush=True)


def save_fig(fig, path_stem):
    fig.savefig(str(path_stem) + ".png", dpi=300)
    fig.savefig(str(path_stem) + ".pdf")
    plt.close(fig)


# =====================================================================
# 2. DATA, FEATURES, SPLIT, TARGETS
# =====================================================================

def load_data(path, quick=False):
    section("LOADING DATA")
    if not os.path.exists(path):
        raise FileNotFoundError("Dataset not found: %s" % path)
    df = pd.read_csv(path, sep=";", na_values=["?", "nan", "NaN"], low_memory=False)
    df["datetime"] = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str),
                                    dayfirst=True, errors="coerce")
    df = df.dropna(subset=["datetime"]).set_index("datetime").drop(columns=["Date", "Time"])
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    print("Raw rows: %d; rows with missing values: %d" % (len(df), df.isna().any(axis=1).sum()))
    df = df.interpolate(method="time").ffill().bfill()
    df = df.resample(RESAMPLE_RULE).mean().interpolate(method="time").ffill().bfill()
    if quick:
        df = df.iloc[-25000:]
    print("Resampled rows: %d" % len(df))
    return df


def create_features(df):
    section("FEATURE ENGINEERING")
    df = df.copy()
    idx = df.index
    hours, dow, month = idx.hour.values, idx.dayofweek.values, idx.month.values
    df["hour"], df["minute"], df["day_of_week"] = hours, idx.minute.values, dow
    df["day_of_month"], df["month"], df["quarter"] = idx.day.values, month, idx.quarter.values
    df["week_of_year"] = np.asarray(idx.isocalendar().week).astype(int)
    df["is_weekend"] = (dow >= 5).astype(int)
    df["is_morning"] = ((hours >= 6) & (hours <= 11)).astype(int)
    df["is_afternoon"] = ((hours >= 12) & (hours <= 17)).astype(int)
    df["is_evening"] = ((hours >= 18) & (hours <= 22)).astype(int)
    df["is_night"] = ((hours >= 23) | (hours < 6)).astype(int)
    df["is_peak_hour"] = np.isin(hours, [7, 8, 9, 18, 19, 20, 21]).astype(int)
    for name, val, per in (("hour", hours, 24), ("dow", dow, 7), ("month", month, 12)):
        df[name + "_sin"] = np.sin(2 * np.pi * val / per)
        df[name + "_cos"] = np.cos(2 * np.pi * val / per)
    for name, p in LAG_MAP.items():
        df[name] = df[TARGET].shift(p)
    hist = df[TARGET].shift(1)          # never includes the current value
    for label, w in ROLL_MAP.items():
        r = hist.rolling(window=w, min_periods=1)
        df["rolling_%s_mean" % label] = r.mean()
        df["rolling_%s_std" % label] = r.std()
        df["rolling_%s_min" % label] = r.min()
        df["rolling_%s_max" % label] = r.max()
    df["intensity_voltage"] = df["Global_intensity"] * df["Voltage"]
    df["reactive_apparent_ratio"] = df["Global_reactive_power"] / (df["intensity_voltage"] + 1e-6)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    print("Rows after removing incomplete lags: %d" % len(df))
    return df


class Data(object):
    """All rows in one array; each split is a list of target row indices.

    A target at row r with horizon h uses the input window of rows
    r-h-95 ... r-h, i.e. it ends at time t = r-h. Validation and test
    windows may start in the preceding split (inputs only, never labels),
    exactly as in the paper.
    """

    def __init__(self, df):
        n = len(df)
        self.df = df
        self.index = df.index
        self.n_train = int(n * TRAIN_RATIO)
        self.n_val = int(n * VAL_RATIO)
        self.split_rows = {
            "train": np.arange(0, self.n_train),
            "val": np.arange(self.n_train, self.n_train + self.n_val),
            "test": np.arange(self.n_train + self.n_val, n),
        }
        self.y_raw = df[TARGET].values.astype(np.float64)
        train_y = self.y_raw[: self.n_train]
        self.theta1 = float(np.percentile(train_y, 100.0 / 3))
        self.theta2 = float(np.percentile(train_y, 200.0 / 3))
        self.classes = to_classes(self.y_raw, self.theta1, self.theta2)
        self.scaler_y = RobustScaler().fit(train_y.reshape(-1, 1))
        self.y_scaled = self.scaler_y.transform(self.y_raw.reshape(-1, 1)).ravel().astype(np.float32)
        self._X = {}

    def X(self, fset):
        if fset not in self._X:
            cols = feature_set(fset)
            sc = RobustScaler().fit(self.df[cols].values[: self.n_train])
            self._X[fset] = sc.transform(self.df[cols].values).astype(np.float32)
        return self._X[fset]

    def targets(self, split, h):
        rows = self.split_rows[split]
        if split == "train":
            rows = rows[rows >= SEQ_LENGTH + h - 1]
        return rows

    def inverse(self, y_scaled):
        return self.scaler_y.inverse_transform(np.asarray(y_scaled).reshape(-1, 1)).ravel()

    def describe(self, out_dir):
        """S9: class counts per split, counted over the target windows that
        are actually used (horizon 1), plus the paper-ready Table 2."""
        rows, paper = [], []
        names = {"train": "Training", "val": "Validation", "test": "Test"}
        for s in ("train", "val", "test"):
            r = self.split_rows[s]
            t = self.targets(s, 1)
            c = np.bincount(self.classes[t], minlength=3)
            pct = 100.0 * c / c.sum()
            rows.append({"split": s, "samples": len(r), "windows": len(t),
                         "first_target": str(self.index[t[0]]), "last_target": str(self.index[t[-1]]),
                         "Low": int(c[0]), "Medium": int(c[1]), "High": int(c[2]),
                         "Low_%": round(pct[0], 1), "Medium_%": round(pct[1], 1), "High_%": round(pct[2], 1)})
            paper.append({"Split": names[s],
                          "Period": "%s – %s" % (self.index[t[0]].strftime("%b %Y"), self.index[t[-1]].strftime("%b %Y")),
                          "Windows": "{:,}".format(len(t)),
                          "Low": "{:,} ({:.1f}%)".format(c[0], pct[0]),
                          "Medium": "{:,} ({:.1f}%)".format(c[1], pct[1]),
                          "High": "{:,} ({:.1f}%)".format(c[2], pct[2])})
        tab = out_dir / "tables"
        tab.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_dir / "split_and_class_counts.csv", index=False)
        pd.DataFrame(paper).to_csv(tab / "Table2_class_counts_per_split.csv", index=False, encoding="utf-8-sig")
        json.dump({"theta1_kW": self.theta1, "theta2_kW": self.theta2,
                   "source": "33.3rd and 66.7th percentiles of the training split only"},
                  open(out_dir / "class_thresholds.json", "w"), indent=2)
        section("TABLE 2 - CLASS COUNTS PER SPLIT (target windows, horizon 15 min)")
        print(pd.DataFrame(paper).to_string(index=False))
        print("Thresholds (training split only): %.3f kW, %.3f kW" % (self.theta1, self.theta2))


def to_classes(values, t1, t2):
    v = np.asarray(values)
    c = np.ones(len(v), dtype=np.int32)
    c[v <= t1] = 0
    c[v > t2] = 2
    return c


# =====================================================================
# 3. METRICS AND STATISTICAL TESTS
# =====================================================================

def regression_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    mse = mean_squared_error(y, p)
    return {"MSE": float(mse), "MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mse)),
            "MAPE": float(np.mean(np.abs(y - p) / np.maximum(np.abs(y), 0.05)) * 100),
            "R2": float(r2_score(y, p)),
            "bias": float(np.mean(y - p)),
            "cum_energy_error_%": float((p.sum() - y.sum()) / y.sum() * 100)}


def classification_metrics(c, pred, prob=None):
    pr, rc, f1, sup = precision_recall_fscore_support(c, pred, labels=[0, 1, 2], zero_division=0)
    out = {"Accuracy": float(accuracy_score(c, pred)),
           "Macro_precision": float(pr.mean()), "Macro_recall": float(rc.mean()),
           "Macro_F1": float(f1.mean())}
    for i, n in enumerate(CLASS_NAMES):
        out["Precision_" + n], out["Recall_" + n], out["F1_" + n] = float(pr[i]), float(rc[i]), float(f1[i])
    if prob is not None:
        try:
            out["Macro_ROC_AUC"] = float(roc_auc_score(c, prob, multi_class="ovr", average="macro"))
        except ValueError:
            out["Macro_ROC_AUC"] = float("nan")
    return out


def diebold_mariano(e_model, e_ref, h=1, power=1):
    """DM test of equal accuracy; d = |e_model|^p - |e_ref|^p.

    Negative statistic = model more accurate than the reference. Uses a
    Newey-West (Bartlett) HAC variance, because 15-min errors are strongly
    autocorrelated, with lag max(h-1, 4(n/100)^(2/9)), and the
    Harvey-Leybourne-Newbold small-sample correction.
    """
    d = np.abs(np.asarray(e_model, float)) ** power - np.abs(np.asarray(e_ref, float)) ** power
    n = len(d)
    dc = d - d.mean()
    L = max(h - 1, int(math.floor(4 * (n / 100.0) ** (2.0 / 9))))
    var = np.dot(dc, dc) / n
    for k in range(1, L + 1):
        var += 2 * (1 - k / (L + 1.0)) * np.dot(dc[k:], dc[:-k]) / n
    if var <= 0:
        return float("nan"), float("nan")
    dm = d.mean() / math.sqrt(var / n)
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / float(n)) / n)
    stat = dm * hln
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def mcnemar(c, pred_model, pred_ref):
    """McNemar test with continuity correction; b = model right, ref wrong."""
    a, r = pred_model == c, pred_ref == c
    b, cc = int(np.sum(a & ~r)), int(np.sum(~a & r))
    if b + cc == 0:
        return 0.0, 1.0, b, cc
    chi = (abs(b - cc) - 1) ** 2 / float(b + cc)
    return float(chi), float(stats.chi2.sf(chi, 1)), b, cc


def _macro_f1_fast(c, p):
    cm = np.bincount(c * 3 + p, minlength=9).reshape(3, 3).astype(float)
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    return f1.mean()


def block_bootstrap_f1_diff(c, p_model, p_ref, reps=BOOTSTRAP_REPS, block=BOOTSTRAP_BLOCK, seed=0):
    """95% moving-block bootstrap CI of macro-F1(model) - macro-F1(ref)."""
    rng = np.random.RandomState(seed)
    n = len(c)
    nb = int(math.ceil(n / float(block)))
    diffs = np.empty(reps)
    for i in range(reps):
        starts = rng.randint(0, n - block + 1, size=nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        diffs[i] = _macro_f1_fast(c[idx], p_model[idx]) - _macro_f1_fast(c[idx], p_ref[idx])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# =====================================================================
# 4. KERAS MODELS (only defined when TensorFlow is available)
# =====================================================================

if tf is not None:

    class WeightedSparseFocalLoss(keras.losses.Loss):
        def __init__(self, class_weights, gamma=1.5,
                     reduction=keras.losses.Reduction.AUTO, name="weighted_sparse_focal_loss"):
            super(WeightedSparseFocalLoss, self).__init__(reduction=reduction, name=name)
            self.class_weights = [float(w) for w in class_weights]
            self.gamma = float(gamma)

        def call(self, y_true, y_pred):
            y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
            eps = keras.backend.epsilon()
            y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
            idx = tf.stack([tf.range(tf.shape(y_true)[0]), y_true], axis=1)
            p_t = tf.gather_nd(y_pred, idx)
            w = tf.gather(tf.constant(self.class_weights, tf.float32), y_true)
            return w * tf.pow(1.0 - p_t, self.gamma) * (-tf.math.log(p_t))

        def get_config(self):
            cfg = super(WeightedSparseFocalLoss, self).get_config()
            cfg.update({"class_weights": self.class_weights, "gamma": self.gamma})
            return cfg

    class PositionEmbedding(layers.Layer):
        def __init__(self, length, dim, **kw):
            super(PositionEmbedding, self).__init__(**kw)
            self.length, self.dim = length, dim
            self.emb = layers.Embedding(length, dim)

        def call(self, x):
            return x + tf.cast(self.emb(tf.range(self.length)), x.dtype)

        def get_config(self):
            cfg = super(PositionEmbedding, self).get_config()
            cfg.update({"length": self.length, "dim": self.dim})
            return cfg

    def l2():
        return regularizers.l2(L2_REG)

    def encoder_block(x, prefix, heads=4, key_dim=32, ff=192, drop=0.20):
        att = layers.MultiHeadAttention(num_heads=heads, key_dim=key_dim, dropout=0.10,
                                        name=prefix + "_mha")(x, x)
        x = layers.LayerNormalization(name=prefix + "_norm1")(layers.Add(name=prefix + "_res1")([x, att]))
        f = layers.Dense(ff, activation="relu", kernel_regularizer=l2(), name=prefix + "_ff1")(x)
        f = layers.Dropout(drop, name=prefix + "_ffdrop")(f)
        f = layers.Dense(x.shape[-1], activation="relu", kernel_regularizer=l2(), name=prefix + "_ff2")(f)
        return layers.LayerNormalization(name=prefix + "_norm2")(layers.Add(name=prefix + "_res2")([x, f]))

    def build_mt(n_features, heads=("regression", "classification"), use_cnn=True, use_attention=True):
        """Proposed MT-CNN-BiLSTM-MHA and its ablations (one builder, S4)."""
        inp = keras.Input((SEQ_LENGTH, n_features), name="power_input")
        x = layers.LayerNormalization(name="input_layer_norm")(inp)
        if use_cnn:
            x = layers.Conv1D(64, 3, padding="same", activation="relu", kernel_regularizer=l2(), name="cnn_conv_1")(x)
            x = layers.BatchNormalization(name="cnn_bn_1")(x)
            x = layers.Conv1D(96, 5, padding="same", activation="relu", kernel_regularizer=l2(), name="cnn_conv_2")(x)
            x = layers.BatchNormalization(name="cnn_bn_2")(x)
            x = layers.SpatialDropout1D(0.15, name="cnn_spatial_dropout")(x)
        x = layers.Bidirectional(layers.LSTM(96, return_sequences=True, dropout=0.10,
                                             kernel_regularizer=l2(), name="lstm"),
                                 name="bidirectional_lstm")(x)
        x = layers.LayerNormalization(name="lstm_norm")(x)
        if use_attention:
            x = encoder_block(x, "attention")
        avg = layers.GlobalAveragePooling1D(name="global_average_pooling")(x)
        mx = layers.GlobalMaxPooling1D(name="global_max_pooling")(x)
        outputs = []
        if "regression" in heads:
            r = layers.Concatenate(name="regression_feature_fusion")([avg, mx])
            r = layers.Dense(128, activation="relu", kernel_regularizer=l2(), name="regression_dense_128")(r)
            r = layers.Dropout(0.20, name="regression_dropout_128")(r)
            r = layers.Dense(64, activation="relu", kernel_regularizer=l2(), name="regression_dense_64")(r)
            outputs.append(layers.Dense(1, name="regression", dtype="float32")(r))
        if "classification" in heads:
            last = layers.Lambda(lambda z: z[:, -1, :], name="last_timestep")(x)
            sc = layers.Dense(1, name="classification_attention_scores")(x)
            aw = layers.Softmax(axis=1, name="classification_attention_weights")(sc)
            ap = layers.Lambda(lambda z: tf.reduce_sum(z[0] * z[1], axis=1),
                               name="classification_attention_pool")([x, aw])
            c = layers.Concatenate(name="classification_feature_fusion")([avg, mx, last, ap])
            for units in (256, 128):
                c = layers.Dense(units, activation="relu", kernel_regularizer=l2(),
                                 name="classification_dense_%d" % units)(c)
                c = layers.BatchNormalization(name="classification_bn_%d" % units)(c)
                c = layers.Dropout(DROPOUT, name="classification_dropout_%d" % units)(c)
            c = layers.Dense(64, activation="relu", kernel_regularizer=l2(), name="classification_dense_64")(c)
            outputs.append(layers.Dense(N_CLASSES, activation="softmax", name="classification",
                                        dtype="float32")(c))
        return keras.Model(inp, outputs, name="MT_CNN_BiLSTM_MHA")

    def reg_head(x, name):
        x = layers.Dense(64, activation="relu", kernel_regularizer=l2(), name=name + "_dense_64")(x)
        x = layers.Dropout(0.20, name=name + "_dropout")(x)
        return layers.Dense(1, name="regression", dtype="float32")(x)

    def build_gru(n_features):
        inp = keras.Input((SEQ_LENGTH, n_features))
        x = layers.LayerNormalization()(inp)
        x = layers.GRU(96, return_sequences=True, dropout=0.10, kernel_regularizer=l2())(x)
        x = layers.GRU(64, dropout=0.10, kernel_regularizer=l2())(x)
        return keras.Model(inp, reg_head(x, "gru"), name="GRU")

    def build_bilstm(n_features):
        inp = keras.Input((SEQ_LENGTH, n_features))
        x = layers.LayerNormalization()(inp)
        x = layers.Bidirectional(layers.LSTM(96, return_sequences=True, dropout=0.10, kernel_regularizer=l2()))(x)
        x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.Lambda(lambda z: z[:, -1, :])(x)])
        return keras.Model(inp, reg_head(x, "bilstm"), name="BiLSTM")

    def build_attention(n_features):
        inp = keras.Input((SEQ_LENGTH, n_features))
        x = layers.LayerNormalization()(inp)
        x = layers.Dense(192)(x)
        x = PositionEmbedding(SEQ_LENGTH, 192)(x)
        x = encoder_block(x, "enc1")
        x = encoder_block(x, "enc2")
        x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.Lambda(lambda z: z[:, -1, :])(x)])
        return keras.Model(inp, reg_head(x, "att"), name="Attention_only")

    def build_cnn_lstm(n_features):
        inp = keras.Input((SEQ_LENGTH, n_features))
        x = layers.LayerNormalization()(inp)
        x = layers.Conv1D(64, 3, padding="same", activation="relu", kernel_regularizer=l2())(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv1D(96, 5, padding="same", activation="relu", kernel_regularizer=l2())(x)
        x = layers.BatchNormalization()(x)
        x = layers.LSTM(96, dropout=0.10, kernel_regularizer=l2())(x)
        return keras.Model(inp, reg_head(x, "cnnlstm"), name="CNN_LSTM")

    def build_patch_transformer(n_features, patch=8):
        """PatchTST-style patch Transformer (channel-mixing patches)."""
        n_p = SEQ_LENGTH // patch
        inp = keras.Input((SEQ_LENGTH, n_features))
        x = layers.LayerNormalization()(inp)
        x = layers.Reshape((n_p, patch * n_features))(x)
        x = layers.Dense(128)(x)
        x = PositionEmbedding(n_p, 128)(x)
        for i in range(3):
            x = encoder_block(x, "patch%d" % i, heads=4, key_dim=32, ff=256, drop=0.10)
        x = layers.Flatten()(x)
        return keras.Model(inp, reg_head(x, "patch"), name="PatchTST_style")

    def build_nbeats(_n_features, blocks=6, units=256):
        """Generic N-BEATS on the 96-step target history (univariate)."""
        inp = keras.Input((SEQ_LENGTH,))
        res, fc = inp, None
        for b in range(blocks):
            h = res
            for k in range(4):
                h = layers.Dense(units, activation="relu", name="nb%d_fc%d" % (b, k))(h)
            back = layers.Dense(SEQ_LENGTH, name="nb%d_back" % b)(h)
            fore = layers.Dense(1, name="nb%d_fore" % b)(h)
            res = layers.Subtract(name="nb%d_res" % b)([res, back])
            fc = fore if fc is None else layers.Add(name="nb%d_sum" % b)([fc, fore])
        out = layers.Activation("linear", name="regression", dtype="float32")(fc)
        return keras.Model(inp, out, name="N_BEATS")


# ---------------------------------------------------------------------
# Model registry: one entry per row of Tables 5/6. "builder" names a
# function above; "heads" are the trained outputs.
# ---------------------------------------------------------------------

def model_specs():
    mt = {"kind": "deep", "builder": "build_mt", "input": "features", "fset": "full",
          "heads": ["regression", "classification"], "lambda_r": LAMBDA_R,
          "kw": {"use_cnn": True, "use_attention": True}}

    def v(**over):
        s = json.loads(json.dumps(mt))
        for k, val in over.items():
            if k in s["kw"]:
                s["kw"][k] = val
            else:
                s[k] = val
        return s

    specs = {
        # --- group: main
        "proposed": dict(mt, group="main", label="MT-CNN-BiLSTM-MHA (proposed)"),
        "persistence": {"kind": "naive", "lag": "h", "group": "main", "label": "Persistence"},
        "seasonal_daily": {"kind": "naive", "lag": 96, "group": "main", "label": "Seasonal naive (1 day)"},
        "seasonal_weekly": {"kind": "naive", "lag": 672, "group": "main", "label": "Seasonal naive (1 week)"},
        "gbdt": {"kind": "gbdt", "fset": "full", "group": "main", "label": "Gradient-boosted trees"},
        # --- group: deep_baselines (regression-only, same protocol)
        "gru": dict(kind="deep", builder="build_gru", input="features", fset="full",
                    heads=["regression"], group="deep_baselines", label="GRU", kw={}),
        "bilstm": dict(kind="deep", builder="build_bilstm", input="features", fset="full",
                       heads=["regression"], group="deep_baselines", label="BiLSTM", kw={}),
        "attention_only": dict(kind="deep", builder="build_attention", input="features", fset="full",
                               heads=["regression"], group="deep_baselines", label="Attention-only", kw={}),
        "cnn_lstm": dict(kind="deep", builder="build_cnn_lstm", input="features", fset="full",
                         heads=["regression"], group="deep_baselines", label="CNN-LSTM", kw={}),
        "patch_transformer": dict(kind="deep", builder="build_patch_transformer", input="features",
                                  fset="full", heads=["regression"], group="deep_baselines",
                                  label="PatchTST-style Transformer", kw={}),
        "nbeats": dict(kind="deep", builder="build_nbeats", input="target", fset="full",
                       heads=["regression"], group="deep_baselines", label="N-BEATS (generic)", kw={}),
        # --- group: ablation
        "single_reg": v(heads=["regression"], group="ablation", label="Single-task regression"),
        "single_cls": v(heads=["classification"], group="ablation", label="Single-task classification"),
        "no_cnn": v(use_cnn=False, group="ablation", label="Without CNN front end"),
        "no_attention": v(use_attention=False, group="ablation", label="Without attention block"),
        "no_same_time_elec": v(fset="no_same_time_elec", group="ablation",
                               label="Without same-time electrical inputs"),
    }
    for lr_ in LAMBDA_SWEEP:
        key = "lambda_r_%.1f" % lr_
        specs[key] = v(lambda_r=lr_, group="lambda", label="lambda_r = %.1f, lambda_c = %.1f" % (lr_, 1 - lr_))
    return specs


# =====================================================================
# 5. TRAINING AND EVALUATION OF ONE RUN
# =====================================================================

def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)
        if DETERMINISTIC_OPS:
            tf.config.experimental.enable_op_determinism()


def default_lr():
    if LEARNING_RATE is not None:
        return LEARNING_RATE
    return BASE_LR * math.sqrt(BATCH_SIZE / float(BASE_BATCH))


def check_device(allow_cpu):
    """Stop early if TensorFlow cannot see the GPU (the usual cause of very
    slow training, especially on Windows)."""
    gpus = tf.config.list_physical_devices("GPU")
    section("DEVICE")
    print("TensorFlow %s | built with CUDA: %s" % (tf.__version__, tf.test.is_built_with_cuda()))
    if gpus:
        for g in gpus:
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except RuntimeError:
                pass
            print("Using GPU: %s" % g.name)
        return
    msg = ("NO GPU VISIBLE TO TENSORFLOW - training would run on the CPU, 10-50x slower.\n"
           "On Windows, TensorFlow 2.10 is the last version with native GPU support and needs\n"
           "CUDA 11.2 and cuDNN 8.1 (conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0).\n"
           "Run with --allow-cpu to train on the CPU anyway.")
    if allow_cpu:
        print("WARNING: " + msg)
    else:
        raise SystemExit(msg)


def class_weights_for(c):
    counts = np.maximum(np.bincount(c, minlength=N_CLASSES).astype(float), 1.0)
    w = counts.sum() / (N_CLASSES * counts)
    return (w / w.mean()).tolist()


def make_dataset(data, spec, rows, h, shuffle, seed, batch=None):
    """tf.data pipeline: gathers each 96-step window on the fly (no full
    window materialisation, much faster than a Python Sequence)."""
    src = data.X(spec["fset"]) if spec["input"] == "features" else data.y_scaled
    # Keep the arrays in CPU memory: tf.data runs on the CPU, and a GPU copy
    # would be transferred back on every batch.
    with tf.device("/CPU:0"):
        src_t = tf.constant(src)
        yreg = tf.constant(data.y_scaled)
        ycls = tf.constant(data.classes)
        offs = tf.range(-SEQ_LENGTH + 1, 1, dtype=tf.int64)
    heads = spec["heads"]

    batch = batch or BATCH_SIZE
    ds = tf.data.Dataset.from_tensor_slices(np.asarray(rows, np.int64))
    if shuffle:
        ds = ds.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch)

    def fn(r):
        idx = tf.expand_dims(r - h, 1) + tf.expand_dims(offs, 0)
        x = tf.gather(src_t, idx)
        y = {}
        if "regression" in heads:
            y["regression"] = tf.gather(yreg, r)
        if "classification" in heads:
            y["classification"] = tf.gather(ycls, r)
        return x, y
    return ds.map(fn, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


if tf is not None:
    class EpochTimer(callbacks.Callback):
        """Training time per epoch (reported in the paper)."""

        def on_train_begin(self, logs=None):
            self.times = []

        def on_epoch_begin(self, epoch, logs=None):
            self._t = time.time()

        def on_epoch_end(self, epoch, logs=None):
            self.times.append(time.time() - self._t)
            if epoch == 0:
                ep = self.times[0]
                print("\n[time] first epoch %.0f s (includes graph building). Worst case for "
                      "%d epochs: %.1f h; with early stopping usually much less."
                      % (ep, self.params.get("epochs", EPOCHS), ep * self.params.get("epochs", EPOCHS) / 3600),
                      flush=True)

    class BestCheckpoint(callbacks.Callback):
        """Saves weights whenever the monitored validation metric improves.
        Accepts several candidate names, because Keras prefixes metric names
        with the output name only for multi-output models."""

        def __init__(self, path, candidates, mode):
            super(BestCheckpoint, self).__init__()
            self.path, self.candidates, self.mode = path, candidates, mode
            self.best, self.best_epoch, self.key = None, None, None

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            key = next((k for k in self.candidates if k in logs), None)
            if key is None:
                return
            self.key = key
            v = float(logs[key])
            better = self.best is None or (v < self.best if self.mode == "min" else v > self.best)
            if better:
                self.best, self.best_epoch = v, epoch + 1
                self.model.save_weights(self.path)


def compile_model(model, spec, cw, lr):
    heads = spec["heads"]
    loss, weights, metrics = {}, {}, {}
    lam_r = spec.get("lambda_r", LAMBDA_R)
    if "regression" in heads:
        loss["regression"] = keras.losses.Huber(delta=1.0)
        weights["regression"] = lam_r if len(heads) == 2 else 1.0
        metrics["regression"] = [keras.metrics.MeanAbsoluteError(name="mae")]
    if "classification" in heads:
        loss["classification"] = WeightedSparseFocalLoss(cw, gamma=FOCAL_GAMMA)
        weights["classification"] = (1 - lam_r) if len(heads) == 2 else 1.0
        metrics["classification"] = [keras.metrics.SparseCategoricalAccuracy(name="accuracy")]
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
                  loss=loss, loss_weights=weights, metrics=metrics,
                  steps_per_execution=STEPS_PER_EXECUTION)


def build(spec, data):
    n_f = data.X(spec["fset"]).shape[1]
    fn = globals()[spec["builder"]]
    kw = dict(spec.get("kw", {}))
    if spec["builder"] == "build_mt":
        kw["heads"] = tuple(spec["heads"])
    model = fn(n_f, **kw)
    frozen = [l.name for l in model.layers if not l.trainable]
    if frozen:   # S4 bug check
        raise RuntimeError("Frozen layers found: %s" % frozen)
    return model


def monitors(spec):
    """Checkpoint monitors (S5): combined validation loss (main), best
    validation accuracy and best validation MAE."""
    m = {"combined": (["val_loss"], "min")}
    if "classification" in spec["heads"]:
        m["best_cls"] = (["val_classification_accuracy", "val_accuracy"], "max")
    if "regression" in spec["heads"]:
        m["best_reg"] = (["val_regression_mae", "val_mae"], "min")
    return m


def fit(model, spec, data, h, seed, lr, epochs, ckpt_dir):
    cw = class_weights_for(data.classes[data.targets("train", h)])
    compile_model(model, spec, cw, lr)
    tr = make_dataset(data, spec, data.targets("train", h), h, True, seed)
    va = make_dataset(data, spec, data.targets("val", h), h, False, seed)
    cbs, ckpts = [], {}
    for name, (cands, mode) in monitors(spec).items():
        ckpts[name] = BestCheckpoint(str(ckpt_dir / ("%s.weights.h5" % name)), cands, mode)
        cbs.append(ckpts[name])
    timer = EpochTimer()
    cbs += [callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=EARLY_STOP_PATIENCE,
                                    restore_best_weights=False, verbose=1),
            callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5,
                                        patience=LR_PATIENCE, min_lr=1e-7, verbose=1),
            timer]
    hist = model.fit(tr, validation_data=va, epochs=epochs, callbacks=cbs, verbose=2)
    return hist.history, ckpts, timer.times


def predict(model, spec, data, rows, h):
    ds = make_dataset(data, spec, rows, h, False, 0, batch=512)
    t0 = time.time()
    out = model.predict(ds, verbose=0)
    infer = (time.time() - t0) / len(rows)
    if not isinstance(out, list):
        out = [out]
    res, k = {}, 0
    if "regression" in spec["heads"]:
        res["y_pred"] = data.inverse(out[k].ravel())
        k += 1
    if "classification" in spec["heads"]:
        res["prob"] = out[k]
    return res, infer


def layer_table(model, path):
    rows = [{"layer": l.name, "type": l.__class__.__name__,
             "output_shape": str(getattr(l, "output_shape", "")),
             "parameters": l.count_params()} for l in model.layers]
    t = pd.DataFrame(rows)
    t.loc[len(t)] = ["TOTAL", "", "", int(t["parameters"].sum())]
    t.to_csv(path, index=False)


def tune_lr(spec_name, spec, data, out_dir):
    """Same learning-rate search budget for every deep model (S2)."""
    f = out_dir / "tuning" / ("%s.json" % spec_name)
    if f.exists():
        return json.load(open(f))["best_lr"]
    f.parent.mkdir(parents=True, exist_ok=True)
    scores = {}
    for lr in TUNE_LRS:
        set_seed(SEEDS[0])
        keras.backend.clear_session()
        model = build(spec, data)
        d = out_dir / "tuning" / ("%s_lr%g" % (spec_name, lr))
        d.mkdir(parents=True, exist_ok=True)
        hist, _, _ = fit(model, spec, data, 1, SEEDS[0], lr, TUNE_EPOCHS, d)
        scores[str(lr)] = float(np.min(hist["val_loss"]))
    best = float(min(scores, key=scores.get))
    json.dump({"scores_val_loss": scores, "best_lr": best, "epochs": TUNE_EPOCHS,
               "seed": SEEDS[0]}, open(f, "w"), indent=2)
    return best


def run_one(name, spec, data, h, seed, out_dir, epochs, tune):
    run_dir = out_dir / ("h%d" % h) / name / ("seed_%d" % seed)
    done = run_dir / "result.json"
    if done.exists():
        print("skip (done): %s h=%d seed=%d" % (name, h, seed))
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    section("RUN %s | horizon %d | seed %d" % (name, h, seed))
    set_seed(seed)
    test_rows = data.targets("test", h)
    y_true = data.y_raw[test_rows]
    result = {"model": name, "label": spec["label"], "horizon": h, "seed": seed,
              "n_test": int(len(test_rows)), "protocol": {}}
    arrays = {}

    if spec["kind"] == "naive":
        lag = h if spec["lag"] == "h" else int(spec["lag"] * math.ceil(h / float(spec["lag"])))
        y_pred = data.y_raw[test_rows - lag]
        result["checkpoints"] = {"main": {"regression": regression_metrics(y_true, y_pred)}}
        arrays["main_y_pred"] = y_pred

    elif spec["kind"] == "gbdt":
        result["checkpoints"] = {"main": gbdt_run(spec, data, h, seed, arrays, result)}

    else:
        if tf is None:
            raise RuntimeError("TensorFlow is required for deep models.")
        keras.backend.clear_session()
        lr = tune_lr(name, spec, data, out_dir) if tune else default_lr()
        model = build(spec, data)
        if seed == SEEDS[0]:
            layer_table(model, run_dir / "layer_parameters.csv")
        t0 = time.time()
        hist, ckpts, ep_times = fit(model, spec, data, h, seed, lr, epochs, run_dir)
        pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
        result["protocol"] = {
            "learning_rate": lr, "batch_size": BATCH_SIZE, "max_epochs": epochs,
            "mixed_precision": MIXED_PRECISION, "steps_per_execution": STEPS_PER_EXECUTION,
            "early_stopping": "val_loss, patience %d" % EARLY_STOP_PATIENCE,
            "lr_schedule": "halve on val_loss plateau (%d epochs), min 1e-7" % LR_PATIENCE,
            "loss_weights": {"lambda_r": spec.get("lambda_r") if len(spec["heads"]) == 2 else None},
            "heads": spec["heads"], "feature_set": spec["fset"], "input": spec["input"],
            "kw": spec.get("kw", {}), "parameters": int(model.count_params()),
            "trainable_parameters": int(np.sum([v.shape.num_elements() for v in model.trainable_weights])),
            "epochs_run": len(hist["loss"]),
            "mean_epoch_seconds": float(np.mean(ep_times)), "train_seconds": time.time() - t0,
        }
        result["checkpoints"] = {}
        for ck, cb in ckpts.items():
            if cb.best_epoch is None:
                print("WARNING: no checkpoint saved for %s (monitor not found)" % ck)
                continue
            model.load_weights(cb.path)
            pred, infer = predict(model, spec, data, test_rows, h)
            m = {"best_epoch": cb.best_epoch, "monitor": cb.key,
                 "inference_ms_per_window": infer * 1000}
            if "y_pred" in pred:
                m["regression"] = regression_metrics(y_true, pred["y_pred"])
                arrays["%s_y_pred" % ck] = pred["y_pred"]
                # "Regression + thresholds" classification from the forecast
                thr = to_classes(pred["y_pred"], data.theta1, data.theta2)
                m["threshold_classification"] = classification_metrics(data.classes[test_rows], thr)
                arrays["%s_thr_pred" % ck] = thr
            if "prob" in pred:
                cp = pred["prob"].argmax(1)
                m["classification"] = classification_metrics(data.classes[test_rows], cp, pred["prob"])
                arrays["%s_prob" % ck] = pred["prob"].astype(np.float32)
            result["checkpoints"][ck] = m
        result["checkpoints"]["main"] = result["checkpoints"]["combined"]
        for k in list(arrays):
            if k.startswith("combined_"):
                arrays["main_" + k[len("combined_"):]] = arrays[k]
        if name == "proposed" and seed == SHAP_SEED and h == SHAP_HORIZON:
            model.load_weights(ckpts["combined"].path)
            explain(model, spec, data, out_dir / "shap")
        for cb in ckpts.values():          # keep disk use down; weights of the
            if seed != SEEDS[0] and os.path.exists(cb.path):   # first seed are kept
                os.remove(cb.path)

    np.savez_compressed(run_dir / "predictions.npz", test_rows=test_rows, **arrays)
    json.dump(result, open(done, "w"), indent=2)
    main_m = result["checkpoints"]["main"]
    print(json.dumps({k: main_m[k] for k in main_m if k in ("regression", "classification")}, indent=1)[:1500])


def gbdt_run(spec, data, h, seed, arrays, result):
    """Gradient-boosted trees on the feature row at time t (S3)."""
    X = data.X(spec["fset"])
    tr, va, te = (data.targets(s, h) for s in ("train", "val", "test"))
    try:
        import lightgbm as lgb
        common = dict(n_estimators=3000, learning_rate=0.03, num_leaves=63, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
        reg = lgb.LGBMRegressor(**common)
        reg.fit(X[tr - h], data.y_raw[tr], eval_set=[(X[va - h], data.y_raw[va])],
                callbacks=[lgb.early_stopping(100, verbose=False)])
        clf = lgb.LGBMClassifier(class_weight="balanced", **common)
        clf.fit(X[tr - h], data.classes[tr], eval_set=[(X[va - h], data.classes[va])],
                callbacks=[lgb.early_stopping(100, verbose=False)])
        result["protocol"] = {"library": "lightgbm " + lgb.__version__, "params": common,
                              "early_stopping": "100 rounds on the validation split"}
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
        common = dict(max_iter=1000, learning_rate=0.05, max_leaf_nodes=63, early_stopping=True,
                      validation_fraction=0.1, n_iter_no_change=50, random_state=seed)
        reg = HistGradientBoostingRegressor(**common).fit(X[tr - h], data.y_raw[tr])
        clf = HistGradientBoostingClassifier(class_weight="balanced", **common) \
            if "class_weight" in HistGradientBoostingClassifier().get_params() \
            else HistGradientBoostingClassifier(**common)
        clf.fit(X[tr - h], data.classes[tr])
        result["protocol"] = {"library": "scikit-learn HistGradientBoosting (LightGBM not installed)",
                              "params": common}
    t0 = time.time()
    y_pred = reg.predict(X[te - h])
    infer = (time.time() - t0) / len(te)
    prob = clf.predict_proba(X[te - h])
    c_true = data.classes[te]
    arrays["main_y_pred"] = y_pred
    arrays["main_prob"] = prob.astype(np.float32)
    thr = to_classes(y_pred, data.theta1, data.theta2)
    arrays["main_thr_pred"] = thr
    return {"regression": regression_metrics(data.y_raw[te], y_pred),
            "classification": classification_metrics(c_true, prob.argmax(1), prob),
            "threshold_classification": classification_metrics(c_true, thr),
            "inference_ms_per_window": infer * 1000}


# =====================================================================
# 6. EXPLAINABILITY: SHAP FOR BOTH HEADS + ATTENTION WEIGHTS (S7)
# =====================================================================

def explain(model, spec, data, out):
    section("SHAP AND ATTENTION ANALYSIS")
    try:
        import shap
    except ImportError:
        print("SHAP not installed (pip install shap); skipping.")
        return
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(SHAP_SEED)
    X = data.X(spec["fset"])
    cols = feature_set(spec["fset"])
    offs = np.arange(-SEQ_LENGTH + 1, 1)

    def windows(rows):
        return X[(rows - 1)[:, None] + offs[None, :]]

    tr = data.targets("train", 1)
    te = data.targets("test", 1)
    bg = windows(rng.choice(tr, SHAP_BACKGROUND, replace=False))
    sel = []
    for k in range(N_CLASSES):
        pool = te[data.classes[te] == k]
        sel.append(rng.choice(pool, min(SHAP_PER_CLASS, len(pool)), replace=False))
    sel = np.sort(np.concatenate(sel))
    ex = windows(sel)
    info = {"background": "%d random training windows" % len(bg),
            "explained": "%d test windows, stratified by true class (%d per class)" % (len(ex), SHAP_PER_CLASS),
            "explainer": "shap.GradientExplainer", "shap_version": shap.__version__}

    summaries = {}
    for head in ("regression", "classification"):
        sub = keras.Model(model.input, model.get_layer(head).output)
        sv = shap.GradientExplainer(sub, bg).shap_values(ex)
        if isinstance(sv, list):
            sv = np.stack(sv, axis=-1)              # (n, 96, F, outputs)
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., None]
        a = np.abs(sv)
        feat = a.mean(axis=(0, 1, 3))
        temp = a.mean(axis=(0, 2, 3))
        pd.DataFrame({"feature": cols, "readable": [readable(c) for c in cols],
                      "mean_abs_shap": feat}).sort_values("mean_abs_shap", ascending=False) \
            .to_csv(out / ("shap_features_%s.csv" % head), index=False)
        pd.DataFrame({"step": np.arange(SEQ_LENGTH), "mean_abs_shap": temp}) \
            .to_csv(out / ("shap_temporal_%s.csv" % head), index=False)
        if head == "classification":
            for k, n in enumerate(CLASS_NAMES):
                pd.DataFrame({"feature": cols, "mean_abs_shap": a[..., k].mean(axis=(0, 1))}) \
                    .sort_values("mean_abs_shap", ascending=False) \
                    .to_csv(out / ("shap_features_classification_%s.csv" % n), index=False)
        summaries[head] = (feat, temp)

    att_model = keras.Model(model.input, model.get_layer("classification_attention_weights").output)
    att = att_model.predict(ex, verbose=0)[..., 0].mean(0)
    pd.DataFrame({"step": np.arange(SEQ_LENGTH), "attention_weight": att}) \
        .to_csv(out / "attention_weights_temporal.csv", index=False)
    rho, p = stats.spearmanr(att, summaries["classification"][1])
    rho_heads, p_heads = stats.spearmanr(summaries["regression"][0], summaries["classification"][0])
    info.update({"spearman_attention_vs_shap_temporal_cls": [float(rho), float(p)],
                 "spearman_feature_ranking_reg_vs_cls": [float(rho_heads), float(p_heads)]})
    json.dump(info, open(out / "shap_info.json", "w"), indent=2)

    # Figure 10 replacement: features (both heads) + temporal profiles.
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 3.0), gridspec_kw={"width_ratios": [1.1, 1.1, 1.3]})
    for j, head in enumerate(("regression", "classification")):
        feat = summaries[head][0]
        order = np.argsort(feat)[-15:]
        ax[j].barh([readable(cols[i]) for i in order], feat[order], color="#3a6ea5")
        ax[j].set_title("(%s) %s head" % ("ab"[j], head.capitalize()))
        ax[j].set_xlabel("Mean |SHAP|")
    t_reg = summaries["regression"][1] / summaries["regression"][1].max()
    t_cls = summaries["classification"][1] / summaries["classification"][1].max()
    steps = np.arange(SEQ_LENGTH) - (SEQ_LENGTH - 1)
    ax[2].plot(steps * 0.25, t_reg, label="SHAP, regression")
    ax[2].plot(steps * 0.25, t_cls, label="SHAP, classification")
    ax[2].plot(steps * 0.25, att / att.max(), "--", label="Attention weight")
    ax[2].set_xlabel("Hours before forecast origin")
    ax[2].set_ylabel("Relative importance")
    ax[2].set_title("(c) Importance by time step")
    ax[2].legend()
    fig.tight_layout()
    save_fig(fig, out / "Fig_shap_both_heads")


# =====================================================================
# 7. SUMMARY: MEAN +/- SD TABLES, SIGNIFICANCE TESTS, FIGURES
# =====================================================================

def load_runs(out_dir):
    runs = []
    for f in sorted(out_dir.glob("h*/*/seed_*/result.json")):
        r = json.load(open(f))
        r["_npz"] = str(f.parent / "predictions.npz")
        runs.append(r)
    return runs


def pairs(ref, seeds):
    """Seed pairs for tests: same seed when both have it; a deterministic
    single-seed baseline is compared with every seed of the proposed model."""
    if len(seeds) == 1:
        only = list(seeds)[0]
        return [(r, only) for r in sorted(ref)]
    return [(s, s) for s in sorted(seeds) if s in ref]


def pm(values, nd=3):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return "–"
    if len(v) == 1:
        return ("%." + str(nd) + "f") % v[0]
    return ("%." + str(nd) + "f ± %." + str(nd) + "f") % (v.mean(), v.std(ddof=1))


def summarize(out_dir, data):
    section("SUMMARY TABLES AND TESTS")
    runs = load_runs(out_dir)
    if not runs:
        print("No finished runs found.")
        return
    specs = model_specs()
    tab_dir = out_dir / "tables"
    tab_dir.mkdir(exist_ok=True)
    by = {}
    for r in runs:
        by.setdefault((r["horizon"], r["model"]), {})[r["seed"]] = r

    def arr(r, key):
        z = np.load(r["_npz"])
        return z[key] if key in z.files else None

    for h in sorted(set(k[0] for k in by)):
        test_rows = data.targets("test", h) if data is not None else None
        ref = by.get((h, "proposed"), {})
        y_true = data.y_raw[test_rows] if data is not None else None
        c_true = data.classes[test_rows] if data is not None else None
        reg_rows, cls_rows = [], []
        for (hh, name), seeds in sorted(by.items(), key=lambda kv: list(specs).index(kv[0][1])
                                        if kv[0][1] in specs else 99):
            if hh != h:
                continue
            label = specs.get(name, {}).get("label", name)
            ms = [seeds[s]["checkpoints"]["main"] for s in sorted(seeds)]
            # --- regression row
            if any("regression" in m for m in ms):
                row = {"Model": label, "Seeds": len(ms)}
                for k, nd in (("MSE", 4), ("MAE", 4), ("RMSE", 4), ("MAPE", 2), ("R2", 3)):
                    row[k] = pm([m["regression"][k] for m in ms if "regression" in m], nd)
                row["Epochs"] = pm([seeds[s]["protocol"].get("epochs_run") for s in seeds], 0) \
                    if "epochs_run" in list(seeds.values())[0]["protocol"] else "–"
                row["s/epoch"] = pm([seeds[s]["protocol"].get("mean_epoch_seconds") for s in seeds], 0) \
                    if "mean_epoch_seconds" in list(seeds.values())[0]["protocol"] else "–"
                row["ms/window"] = pm([m.get("inference_ms_per_window") for m in ms], 3)
                if name != "proposed" and ref and y_true is not None:
                    st, ps = [], []
                    for s_ref, s in pairs(ref, seeds):
                        a, b = arr(ref[s_ref], "main_y_pred"), arr(seeds[s], "main_y_pred")
                        if a is None or b is None:
                            continue
                        dm, p = diebold_mariano(y_true - a, y_true - b, h=h, power=1)
                        st.append(dm)
                        ps.append(p)
                    if st:
                        row["DM stat (MAE)"] = pm(st, 2)
                        row["DM p (max)"] = "%.3g" % max(ps)
                        row["DM sig. seeds"] = "%d/%d" % (sum(p < 0.05 for p in ps), len(ps))
                reg_rows.append(row)
            # --- classification rows (head, and regression + thresholds)
            for kind, key, lab in (("classification", "main_prob", label),
                                   ("threshold_classification", "main_thr_pred", label + " + thresholds")):
                if not any(kind in m for m in ms):
                    continue
                row = {"Model": lab, "Seeds": len(ms)}
                for k in ["Accuracy", "Macro_F1", "Macro_ROC_AUC"] + ["Recall_" + n for n in CLASS_NAMES]:
                    vals = [m[kind].get(k) for m in ms if kind in m]
                    row[k] = pm(vals, 3) if any(v is not None for v in vals) else "–"
                if not (name == "proposed" and kind == "classification") and ref and c_true is not None:
                    chis, ps, lo, hi = [], [], [], []
                    for s_ref, s in pairs(ref, seeds):
                        a = arr(ref[s_ref], "main_prob")
                        b = arr(seeds[s], key)
                        if a is None or b is None:
                            continue
                        pa = a.argmax(1)
                        pb = b.argmax(1) if b.ndim == 2 else b
                        chi, p, _, _ = mcnemar(c_true, pa, pb)
                        l_, h_ = block_bootstrap_f1_diff(c_true, pa, pb, seed=s)
                        chis.append(chi)
                        ps.append(p)
                        lo.append(l_)
                        hi.append(h_)
                    if chis:
                        row["McNemar p (max)"] = "%.3g" % max(ps)
                        row["McNemar sig. seeds"] = "%d/%d" % (sum(p < 0.05 for p in ps), len(ps))
                        row["ΔMacro-F1 95% CI (proposed − model), mean of seeds"] = \
                            "[%.3f, %.3f]" % (np.mean(lo), np.mean(hi))
                cls_rows.append(row)
        pd.DataFrame(reg_rows).to_csv(tab_dir / ("Table_regression_h%d.csv" % h), index=False)
        pd.DataFrame(cls_rows).to_csv(tab_dir / ("Table_classification_h%d.csv" % h), index=False)
        print("\nHorizon %d steps (%g h): regression" % (h, h * 0.25))
        print(pd.DataFrame(reg_rows).to_string(index=False))
        print("\nHorizon %d steps: classification" % h)
        print(pd.DataFrame(cls_rows).to_string(index=False))

        # Checkpoint comparison for the proposed model (S5)
        if ref:
            rows = []
            for ck in ("combined", "best_cls", "best_reg"):
                ms = [ref[s]["checkpoints"].get(ck) for s in sorted(ref)]
                ms = [m for m in ms if m]
                if not ms:
                    continue
                rows.append({"Checkpoint": ck, "Best epoch": pm([m["best_epoch"] for m in ms], 0),
                             "MAE": pm([m["regression"]["MAE"] for m in ms], 4),
                             "RMSE": pm([m["regression"]["RMSE"] for m in ms], 4),
                             "R2": pm([m["regression"]["R2"] for m in ms], 3),
                             "Accuracy": pm([m["classification"]["Accuracy"] for m in ms], 3),
                             "Macro_F1": pm([m["classification"]["Macro_F1"] for m in ms], 3)})
            pd.DataFrame(rows).to_csv(tab_dir / ("Table_checkpoints_h%d.csv" % h), index=False)

    # Lambda sensitivity
    lam = [(k, v) for k, v in by.items() if k[1].startswith("lambda_r_")]
    if lam:
        rows = []
        for (h, name), seeds in sorted(lam):
            ms = [seeds[s]["checkpoints"]["main"] for s in seeds]
            rows.append({"horizon": h, "lambda_r": float(name.split("_")[-1]),
                         "MAE": pm([m["regression"]["MAE"] for m in ms], 4),
                         "Macro_F1": pm([m["classification"]["Macro_F1"] for m in ms], 3),
                         "MAE_mean": np.mean([m["regression"]["MAE"] for m in ms]),
                         "F1_mean": np.mean([m["classification"]["Macro_F1"] for m in ms])})
        t = pd.DataFrame(rows)
        t.to_csv(tab_dir / "Table_lambda_sensitivity.csv", index=False)
        fig, ax1 = plt.subplots(figsize=(COL1, 2.2))
        ax1.plot(t.lambda_r, t.MAE_mean, "o-", label="MAE (kW)")
        ax1.set_xlabel(r"$\lambda_r$ ($\lambda_c = 1-\lambda_r$)")
        ax1.set_ylabel("MAE (kW)")
        ax2 = ax1.twinx()
        ax2.plot(t.lambda_r, t.F1_mean, "s--", color="C1", label="Macro F1")
        ax2.set_ylabel("Macro F1-score")
        ax2.grid(False)
        fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05))
        save_fig(fig, out_dir / "figures" / "Fig_lambda_sensitivity")

    # Horizon figure
    hs = sorted(set(k[0] for k in by))
    if len(hs) > 1:
        fig, ax = plt.subplots(figsize=(COL1, 2.3))
        for name in ("proposed", "persistence", "seasonal_daily", "gbdt", "cnn_lstm"):
            pts = [(h, [r["checkpoints"]["main"]["regression"]["MAE"] for r in by[(h, name)].values()])
                   for h in hs if (h, name) in by]
            if len(pts) > 1:
                ax.errorbar([p[0] * 0.25 for p in pts], [np.mean(p[1]) for p in pts],
                            yerr=[np.std(p[1], ddof=1) if len(p[1]) > 1 else 0 for p in pts],
                            marker="o", capsize=2, label=specs[name]["label"])
        ax.set_xscale("log")
        ax.set_xlabel("Forecast horizon (h)")
        ax.set_ylabel("Test MAE (kW)")
        ax.legend()
        save_fig(fig, out_dir / "figures" / "Fig_mae_by_horizon")


def figures_for_main_run(out_dir, data):
    """Re-drawn paper figures from the proposed model, seed 42, horizon 1."""
    run = out_dir / "h1" / "proposed" / ("seed_%d" % SEEDS[0])
    if not (run / "result.json").exists():
        return
    fdir = out_dir / "figures"
    fdir.mkdir(exist_ok=True)
    res = json.load(open(run / "result.json"))
    z = np.load(run / "predictions.npz")
    rows = z["test_rows"]
    y, p = data.y_raw[rows], z["main_y_pred"]
    c = data.classes[rows]
    prob = z["main_prob"]
    cp = prob.argmax(1)
    ts = data.index[rows]

    # Fig. 3: learning curves with the selected checkpoint marked (F3)
    hist = pd.read_csv(run / "history.csv")
    ck = res["checkpoints"]["combined"]["best_epoch"]
    fig, ax = plt.subplots(2, 2, figsize=(COL2, 3.8))
    panels = [("loss", "Total loss"), ("classification_accuracy", "Classification accuracy"),
              ("classification_loss", "Focal classification loss"), ("regression_mae", "Regression MAE (scaled)")]
    for a, (k, lab) in zip(ax.ravel(), panels):
        if k in hist:
            a.plot(np.arange(1, len(hist) + 1), hist[k], label="Training")
            a.plot(np.arange(1, len(hist) + 1), hist["val_" + k], label="Validation")
        a.axvline(ck, color="k", ls=":", lw=1, label="Selected epoch (%d)" % ck)
        a.set_xlabel("Epoch")
        a.set_ylabel(lab)
    ax[0, 0].legend()
    for i, a in enumerate(ax.ravel()):
        a.set_title("(%s)" % "abcd"[i], loc="left")
    fig.tight_layout()
    save_fig(fig, fdir / "Fig3_learning_curves")

    # Fig. 4: confusion matrix with counts and row percentages (F6)
    cm = confusion_matrix(c, cp, labels=[0, 1, 2])
    pct = cm / cm.sum(1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(COL1, 2.6))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, "%d\n(%.1f%%)" % (cm[i, j], pct[i, j]), ha="center", va="center",
                    color="white" if pct[i, j] > 55 else "black", fontsize=7.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks(range(3))
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted level")
    ax.set_ylabel("Actual level")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Row percentage (%)")
    save_fig(fig, fdir / "Fig4_confusion_matrix_test")

    # Fig. 5: ROC curves
    fig, ax = plt.subplots(figsize=(COL1, 2.6))
    for k, n in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve((c == k).astype(int), prob[:, k])
        ax.plot(fpr, tpr, label="%s (AUC %.3f)" % (n, roc_auc_score((c == k).astype(int), prob[:, k])))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend()
    save_fig(fig, fdir / "Fig5_roc_test")

    # Fig. 7: 3-day window + residuals + scatter (F4)
    n3 = min(3 * 96, len(y))
    fig = plt.figure(figsize=(COL2, 3.6))
    g = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], height_ratios=[2, 1])
    a1 = fig.add_subplot(g[0, 0])
    a1.plot(ts[:n3], y[:n3], label="Actual", lw=1)
    a1.plot(ts[:n3], p[:n3], label="Forecast", lw=1)
    a1.set_ylabel("Active power (kW)")
    a1.legend(ncol=2)
    a1.set_title("(a) First three days of the test period, 15-min horizon", loc="left")
    a2 = fig.add_subplot(g[1, 0], sharex=a1)
    a2.bar(ts[:n3], (y - p)[:n3], width=0.01, color="0.4")
    a2.axhline(0, color="k", lw=0.6)
    a2.set_ylabel("Residual (kW)")
    a3 = fig.add_subplot(g[:, 1])
    a3.scatter(y, p, s=2, alpha=0.25)
    lim = [0, max(y.max(), p.max())]
    a3.plot(lim, lim, "k--", lw=0.8)
    a3.set_xlabel("Actual (kW)")
    a3.set_ylabel("Forecast (kW)")
    a3.set_title("(b) All test samples", loc="left")
    plt.setp(a1.get_xticklabels(), visible=False)
    for lab in a2.get_xticklabels():
        lab.set_rotation(30)
        lab.set_ha("right")
    fig.tight_layout()
    save_fig(fig, fdir / "Fig7_forecast_window_residuals")

    # Fig. 9: rolling MAE and cumulative energy
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.3))
    ax[0].plot(ts, pd.Series(np.abs(y - p)).rolling(96, min_periods=1).mean().values, lw=0.8)
    ax[0].set_ylabel("Rolling MAE, 1 day (kW)")
    ax[1].plot(ts, np.cumsum(y) * 0.25 / 1000, label="Actual")
    ax[1].plot(ts, np.cumsum(p) * 0.25 / 1000, "--", label="Forecast")
    ax[1].set_ylabel("Cumulative energy (MWh)")
    ax[1].legend()
    for i, a in enumerate(ax):
        a.set_title("(%s)" % "ab"[i], loc="left")
        for lab in a.get_xticklabels():
            lab.set_rotation(30)
    fig.tight_layout()
    save_fig(fig, fdir / "Fig9_rolling_mae_cumulative")


def model_comparison_figure(out_dir):
    f = out_dir / "tables" / "Table_regression_h1.csv"
    runs = load_runs(out_dir)
    if not f.exists() or not runs:
        return
    specs = model_specs()
    d = {}
    for r in runs:
        if r["horizon"] == 1 and "regression" in r["checkpoints"]["main"] \
                and specs.get(r["model"], {}).get("group") in ("main", "deep_baselines"):
            d.setdefault(r["model"], []).append(r["checkpoints"]["main"]["regression"]["MAE"])
    if not d:
        return
    names = sorted(d, key=lambda k: np.mean(d[k]))
    fig, ax = plt.subplots(figsize=(COL2, 2.4))
    ax.bar(range(len(names)), [np.mean(d[n]) for n in names],
           yerr=[np.std(d[n], ddof=1) if len(d[n]) > 1 else 0 for n in names], capsize=2,
           color=["#c0392b" if n == "proposed" else "#7f8c8d" for n in names])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([specs[n]["label"].replace(" (proposed)", "") for n in names], rotation=30, ha="right")
    ax.set_ylabel("Test MAE (kW), mean ± SD")
    save_fig(fig, out_dir / "figures" / "Fig6_model_comparison_mae")


# =====================================================================
# 8. MAIN
# =====================================================================

def environment(out_dir):
    env = {"python": sys.version, "platform": platform.platform(), "seeds": SEEDS,
           "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE or "1e-4 x sqrt(batch/32)",
           "mixed_precision": MIXED_PRECISION}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "matplotlib", "tensorflow", "shap", "lightgbm"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = "not installed"
    if tf is not None:
        env["gpus"] = [str(g) for g in tf.config.list_physical_devices("GPU")]
    json.dump(env, open(out_dir / "environment.json", "w"), indent=2)


def main(argv=None):
    global EPOCHS, SEEDS, OUTPUT_DIR, TUNE_EPOCHS, SHAP_BACKGROUND, SHAP_PER_CLASS, BOOTSTRAP_REPS
    global BATCH_SIZE, LEARNING_RATE, MIXED_PRECISION
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA_FILE)
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    ap.add_argument("--groups", nargs="+", default=["main", "deep_baselines", "ablation"],
                    choices=["main", "deep_baselines", "ablation", "lambda"])
    ap.add_argument("--models", nargs="+", help="run only these model keys")
    ap.add_argument("--horizons", nargs="+", type=int, default=[1])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--tune", action="store_true", help="learning-rate search, same budget for all deep models")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                    help="default 256; 32 reproduces the original paper setting")
    ap.add_argument("--lr", type=float, help="fixed learning rate (default: 1e-4 x sqrt(batch/32))")
    ap.add_argument("--mixed-precision", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="train even if no GPU is visible")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test: small data, 2 epochs, 2 seeds")
    a = ap.parse_args(argv)

    SEEDS = a.seeds
    EPOCHS = a.epochs
    BATCH_SIZE = a.batch_size
    LEARNING_RATE = a.lr
    MIXED_PRECISION = a.mixed_precision
    OUTPUT_DIR = Path(a.out)
    if a.quick:
        SEEDS, EPOCHS, TUNE_EPOCHS = SEEDS[:2], 2, 1
        SHAP_BACKGROUND, SHAP_PER_CLASS, BOOTSTRAP_REPS = 20, 10, 50
        OUTPUT_DIR = Path(a.out + "_quick")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "figures").mkdir(exist_ok=True)
    environment(OUTPUT_DIR)
    if tf is not None and not a.summarize_only:
        check_device(a.allow_cpu)
        if MIXED_PRECISION:
            keras.mixed_precision.set_global_policy("mixed_float16")
            print("Mixed precision: on (float16 compute, float32 outputs)")

    data = Data(create_features(load_data(a.data, quick=a.quick)))
    data.describe(OUTPUT_DIR)

    if not a.summarize_only:
        specs = model_specs()
        names = a.models or [k for k, s in specs.items() if s["group"] in a.groups]
        if tf is None:
            skipped = [n for n in names if specs[n]["kind"] == "deep"]
            if skipped:
                print("TensorFlow not installed: skipping deep models %s" % skipped)
            names = [n for n in names if specs[n]["kind"] != "deep"]
        print("Models: %s\nHorizons: %s\nSeeds: %s" % (names, a.horizons, SEEDS))
        for h in a.horizons:
            for name in names:
                seeds = SEEDS if specs[name]["kind"] != "naive" else SEEDS[:1]
                for s in seeds:
                    run_one(name, specs[name], data, h, s, OUTPUT_DIR, EPOCHS, a.tune)

    summarize(OUTPUT_DIR, data)
    figures_for_main_run(OUTPUT_DIR, data)
    model_comparison_figure(OUTPUT_DIR)
    print("\nAll outputs in: %s" % OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
