"""
Kepler Objects of Interest (KOI) Classifier
============================================
Predicts whether a Kepler transit signal is a real exoplanet
(CONFIRMED) or a FALSE POSITIVE, using labeled data from the
NASA Exoplanet Archive.

HOW TO GET THE DATA
--------------------
1. Go to: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative
2. Click "Download Table" -> choose CSV format -> download.
3. Save the file as "cumulative.csv" in this same folder
   (or update the CSV_PATH variable below).

USAGE
-----
    pip install pandas scikit-learn matplotlib seaborn --break-system-packages
    python kepler_classifier.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
)
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. CONFIG
# ----------------------------------------------------------------------
CSV_PATH = "../data/cumulative.csv"   # path to the downloaded NASA archive CSV

# The NASA CSV has a bunch of comment lines starting with "#" at the top
# before the real header row -- pandas needs to skip those.
COMMENT_CHAR = "#"

# Whether to include the pipeline's own false-positive flags as features.
# These are diagnostic flags produced by the Kepler pipeline itself, so
# including them makes the task almost trivially easy (they're highly
# correlated with the label). Set to False for a "harder", more honest
# model that only uses raw transit/stellar measurements.
INCLUDE_FP_FLAGS = False

# Whether to treat this as 3-class (CONFIRMED / CANDIDATE / FALSE POSITIVE)
# or 2-class (drop CANDIDATE, predict CONFIRMED vs FALSE POSITIVE only).
BINARY_MODE = True


# ----------------------------------------------------------------------
# 2. LOAD DATA
# ----------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, comment=COMMENT_CHAR)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns")
    print("Label distribution:")
    print(df["koi_disposition"].value_counts())
    return df


# ----------------------------------------------------------------------
# 3. FEATURE SELECTION + CLEANING
# ----------------------------------------------------------------------
BASE_FEATURES = [
    "koi_period",       # orbital period (days)
    "koi_duration",     # transit duration (hrs)
    "koi_depth",        # transit depth (ppm)
    "koi_prad",         # planet radius (Earth radii)
    "koi_teq",          # equilibrium temperature (K)
    "koi_insol",        # insolation flux (Earth flux)
    "koi_model_snr",    # transit signal-to-noise ratio
    "koi_steff",        # stellar effective temperature (K)
    "koi_slogg",        # stellar surface gravity
    "koi_srad",         # stellar radius (solar radii)
    "koi_impact",       # impact parameter
]

FP_FLAGS = [
    "koi_fpflag_nt",
    "koi_fpflag_ss",
    "koi_fpflag_co",
    "koi_fpflag_ec",
]


def prepare_features(df: pd.DataFrame):
    df = df.copy()

    if BINARY_MODE:
        df = df[df["koi_disposition"] != "CANDIDATE"]
        df["label"] = (df["koi_disposition"] == "CONFIRMED").astype(int)
        class_names = ["FALSE POSITIVE", "CONFIRMED"]
    else:
        df["label"] = df["koi_disposition"]
        class_names = sorted(df["label"].unique())

    features = BASE_FEATURES + (FP_FLAGS if INCLUDE_FP_FLAGS else [])
    features = [f for f in features if f in df.columns]

    X = df[features]
    y = df["label"]

    print(f"\nUsing {len(features)} features: {features}")
    print(f"Rows after filtering: {len(df)}")

    return X, y, features, class_names


# ----------------------------------------------------------------------
# 4. TRAIN
# ----------------------------------------------------------------------
def build_pipeline() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )),
    ])


# ----------------------------------------------------------------------
# 5. EVALUATE
# ----------------------------------------------------------------------
def evaluate(pipeline, X_test, y_test, class_names):
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("../outputs/confusion_matrix.png", dpi=150)
    print("Saved outputs/confusion_matrix.png")


def plot_feature_importance(pipeline, features):
    clf = pipeline.named_steps["clf"]
    importances = clf.feature_importances_
    order = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 5))
    plt.barh(
        [features[i] for i in order][::-1],
        [importances[i] for i in order][::-1],
    )
    plt.xlabel("Importance")
    plt.title("Feature Importances")
    plt.tight_layout()
    plt.savefig("../outputs/feature_importance.png", dpi=150)
    print("Saved outputs/feature_importance.png")


# ----------------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------------
def main():
    df = load_data(CSV_PATH)
    X, y, features, class_names = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    evaluate(pipeline, X_test, y_test, class_names)
    plot_feature_importance(pipeline, features)


if __name__ == "__main__":
    main()
