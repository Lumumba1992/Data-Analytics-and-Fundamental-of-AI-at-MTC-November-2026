"""
===============================================================================
 MEDIACREST TRAINING COLLEGE
 DATA ANALYSIS & AI FUNDAMENTALS 
 WEEK 4 · DAY 1 : FOUNDATIONS OF HYPOTHESIS TESTING & COMPARING MEANS
-------------------------------------------------------------------------------
 FILE      : session_utils.py
 PURPOSE   : Shared configuration, data loaders and statistical reporting
             helpers used by ALL Day-1 labs.
===============================================================================
"""

from __future__ import annotations

import io
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # headless-safe; figures are saved to disk
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# SECTION 0 : GLOBAL CONFIGURATION
# =============================================================================
DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05          # significance level used throughout Day 1
SEED = 42             # reproducibility for all simulations
rng = np.random.default_rng(SEED)

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titleweight"] = "bold"

RESULTS: list[dict] = []   # every test performed is logged here


# =============================================================================
# SECTION 1 : PRESENTATION HELPERS
# =============================================================================
def banner(title: str, subtitle: str = "") -> None:
    print("\n" + "=" * 79)
    print(f" {title}")
    if subtitle: print(f" {subtitle}")
    print("=" * 79)

def section(title: str, subtitle: str = "") -> None:
    print("\n" + "-" * 79)
    print(f" {title}")
    if subtitle: print(f"   {subtitle}")
    print("-" * 79)

def note(text: str) -> None:
    print(f"   [NOTE] {text}")

def save_fig(fig, filename: str) -> Path:
    path = FIG_DIR / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"   [FIGURE] saved -> {path}")
    return path


# =============================================================================
# SECTION 2 : DATA DICTIONARY FOR churn_detection_data.csv
# =============================================================================
CHURN_COLUMNS = [
    "customer_id", "age", "gender", "marital_status", "education", 
    "employment_status", "tenure_months", "account_type", "num_products", 
    "account_balance", "metric_10", "metric_11", "metric_12", 
    "num_complaints", "satisfaction_score", "metric_15", "flag_16", 
    "flag_17", "flag_18", "churn_flag"
]
INFERRED_COLS = {"num_products", "metric_10", "metric_11", "metric_12",
                 "num_complaints", "metric_15", "flag_16", "flag_17",
                 "flag_18", "churn_flag"}


# =============================================================================
# SECTION 3 : ROBUST DATA LOADERS
# =============================================================================
def load_heart(verbose: bool = True) -> pd.DataFrame:
    """Load the cardiac dataset (Heart.csv) using the global DATA_DIR."""
    path = DATA_DIR / "Heart.csv"
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}. Ensure your 'data' folder is set up correctly.")
    
    df = pd.read_csv(path, na_values=["NA", "na", "?", ""])
    df.columns = [c.strip() for c in df.columns]

    num_cols = ["Age", "Sex", "RestBP", "Chol", "Fbs", "RestECG",
                "MaxHR", "ExAng", "Oldpeak", "Slope", "Ca", "Thal"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["sex_label"] = df["Sex"].map({1: "Male", 0: "Female"})
    df["ahd"] = (df["AHD"].astype(str).str.strip().str.lower()
                 .map({"yes": 1, "no": 0}))
    df["predicted_maxhr"] = 220 - df["Age"]

    if verbose:
        section("DATASET LOADED : Heart.csv",
                "Cardiac patients — clinical benchmarking & group comparison")
        print(f"   Shape                : {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def load_churn(verbose: bool = True) -> pd.DataFrame:
    """
    Load churn_detection_data.csv.
    REPAIRS the missing newlines and injects the missing column headers.
    """
    path = DATA_DIR / "churn_detection_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}.")
        
    # 1. Read raw text and insert newlines before every "CUST..." record
    raw = path.read_text(encoding="utf-8", errors="ignore")
    repaired = re.sub(r'\s*(?="CUST\d{3,6}")', "\n", raw).strip()

    # 2. Parse with explicit column names
    df = pd.read_csv(io.StringIO(repaired), header=None,
                     names=CHURN_COLUMNS, quotechar='"', engine="python")

    # 3. Clean and coerce types
    df = df[df["customer_id"].astype(str).str.match(r"^CUST\d{3,6}$")].copy()
    for c in CHURN_COLUMNS:
        if c not in {"customer_id", "gender", "marital_status", "education",
                     "employment_status", "account_type"}:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 4. Drop duplicates to ensure statistical independence
    df = df.drop_duplicates().drop_duplicates(subset="customer_id", keep="first").reset_index(drop=True)

    df["churn_label"] = df["churn_flag"].map({1: "Churned", 0: "Retained"})
    df["satisfaction_pct"] = df["satisfaction_score"] * 100

    if verbose:
        section("DATASET LOADED : churn_detection_data.csv",
                "Bank customer portfolio — satisfaction, balance & churn")
        print(f"   Analysis-ready rows  : {len(df)}")
    return df


def load_htn(verbose: bool = True) -> pd.DataFrame | None:
    """Load htn_dat.csv if it is usable, otherwise return None."""
    path = DATA_DIR / "htn_dat.csv"
    if not path.exists() or path.stat().st_size < 30:
        if verbose:
            section("DATASET NOTICE : htn_dat.csv",
                    "File missing or empty — falling back to Heart.csv (RestBP)")
        return None
    try:
        df = pd.read_csv(path)
        if df.empty or df.shape[1] < 2:
            raise ValueError("no usable columns")
        return df
    except Exception:
        return None


def load_all(verbose: bool = True) -> dict:
    if verbose:
        banner("WEEK 4 · DAY 1 — DATA LOADING & QUALITY CHECK")
    return {"heart": load_heart(verbose),
            "churn": load_churn(verbose),
            "htn": load_htn(verbose)}


# =============================================================================
# SECTION 4 : DESCRIPTIVES, ASSUMPTION CHECKS & EFFECT SIZES
# =============================================================================
def describe(x, name: str) -> dict:
    x = pd.Series(x).dropna().astype(float)
    return {"variable": name, "n": int(x.size), "mean": x.mean(),
            "sd": x.std(ddof=1), "sem": stats.sem(x),
            "median": x.median(), "min": x.min(), "max": x.max()}

def print_descriptives(samples: dict[str, object]) -> pd.DataFrame:
    tbl = pd.DataFrame([describe(v, k) for k, v in samples.items()])
    print(tbl.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    return tbl

def mean_ci(x, alpha: float = ALPHA) -> tuple[float, float]:
    x = pd.Series(x).dropna().astype(float)
    n, m, se = x.size, x.mean(), stats.sem(x)
    crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
    return m - crit * se, m + crit * se

def check_normality(x, name: str, plot: bool = True, figname: str | None = None) -> dict:
    x = pd.Series(x).dropna().astype(float)
    sw_stat, sw_p = stats.shapiro(x) if 3 <= x.size <= 5000 else (np.nan, np.nan)
    out = {"variable": name, "n": int(x.size),
           "shapiro_W": sw_stat, "shapiro_p": sw_p,
           "skew": stats.skew(x), "kurtosis": stats.kurtosis(x)}

    print(f"   Normality — {name}: n={out['n']}, Shapiro p={sw_p:.4g}, skew={out['skew']:.3f}")
    
    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        sns.histplot(x, kde=True, ax=axes[0], color="#2b7bba")
        axes[0].set_title(f"Distribution of {name}")
        stats.probplot(x, dist="norm", plot=axes[1])
        axes[1].set_title(f"Q-Q Plot — {name}")
        save_fig(fig, figname or f"normality_{re.sub(r'\\W+', '_', name)}.png")
    return out

def cohens_d_one(x, mu0: float) -> float:
    x = pd.Series(x).dropna().astype(float)
    return (x.mean() - mu0) / x.std(ddof=1)

def cohens_d_ind(a, b) -> float:
    a, b = pd.Series(a).dropna().astype(float), pd.Series(b).dropna().astype(float)
    n1, n2 = a.size, b.size
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    return (a.mean() - b.mean()) / sp

def cohens_d_paired(pre, post) -> float:
    d = pd.Series(pd.Series(post).astype(float).values - pd.Series(pre).astype(float).values).dropna()
    return d.mean() / d.std(ddof=1)

def interpret_d(d: float) -> str:
    a = abs(d)
    if a < 0.2:  return "negligible"
    if a < 0.5:  return "small"
    if a < 0.8:  return "medium"
    return "large"

def log_result(**kwargs) -> None:
    RESULTS.append(kwargs)

def save_results(filename: str = "results_day1.csv") -> pd.DataFrame:
    df = pd.DataFrame(RESULTS)
    path = OUT_DIR / filename
    df.to_csv(path, index=False)
    print(f"\n   [RESULTS] {len(df)} tests written -> {path}")
    return df

def decision(p: float, alpha: float = ALPHA) -> str:
    return "REJECT H0 (statistically significant)" if p < alpha else "FAIL TO REJECT H0 (not significant)"