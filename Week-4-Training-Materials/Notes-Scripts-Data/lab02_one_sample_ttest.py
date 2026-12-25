"""
===============================================================================
 WEEK 4 · DAY 1 — LAB 02 (MID-MORNING SESSION)
 THE ONE-SAMPLE t-TEST
===============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from session_utils import (ALPHA, banner, section, note, save_fig, load_heart,
                           load_churn, load_htn, print_descriptives,
                           check_normality, mean_ci, cohens_d_one,
                           interpret_d, decision, log_result)


def one_sample_report(x, mu0: float, variable: str, context: str,
                      alternative: str = "two-sided",
                      unit: str = "", alpha: float = ALPHA) -> dict:
    x = pd.Series(x).dropna().astype(float)
    n, m, sd, se = x.size, x.mean(), x.std(ddof=1), stats.sem(x)
    df = n - 1

    res = stats.ttest_1samp(x, popmean=mu0, alternative=alternative)
    t_stat, p = float(res.statistic), float(res.pvalue)
    lo, hi = mean_ci(x, alpha)
    d = cohens_d_one(x, mu0)

    ha_text = {"two-sided": f"mu != {mu0}", "greater": f"mu > {mu0}",
               "less": f"mu < {mu0}"}[alternative]

    section(f"ONE-SAMPLE t-TEST : {variable}", context)
    print(f"   H0 : mu = {mu0}{unit}")
    print(f"   Ha : {ha_text}{unit}   ({alternative}, alpha = {alpha})")
    print(f"   n = {n} | mean = {m:,.4f}{unit} | sd = {sd:,.4f} | "
          f"SE = {se:,.4f} | difference = {m - mu0:+,.4f}")
    print(f"   t({df}) = {t_stat:.4f} | p-value = {p:.6g}")
    print(f"   {100*(1-alpha):.0f}% CI for the mean : [{lo:,.4f}, {hi:,.4f}]")
    print(f"   Cohen's d = {d:.3f}  ({interpret_d(d)} effect)")
    print(f"   DECISION : {decision(p, alpha)}")

    direction = "above" if m > mu0 else "below"
    if p < alpha:
        print(f"   BUSINESS READING : the observed mean is statistically "
              f"{direction} the {mu0}{unit} benchmark "
              f"(gap {m - mu0:+,.4f}{unit}, {interpret_d(d)} effect).")
    else:
        print(f"   BUSINESS READING : no statistically reliable evidence that "
              f"the mean differs from the {mu0}{unit} benchmark.")

    log_result(lab="Lab02", test="One-sample t", variable=variable,
               alternative=alternative, n=n, mean=m, benchmark=mu0,
               t=t_stat, df=df, p_value=p, ci_low=lo, ci_high=hi,
               effect_size_d=d, effect_magnitude=interpret_d(d),
               significant=p < alpha)
    return {"t": t_stat, "p": p, "ci": (lo, hi), "d": d, "mean": m, "n": n}


def plot_vs_benchmark(x, mu0: float, variable: str, unit: str,
                      figname: str) -> None:
    x = pd.Series(x).dropna().astype(float)
    lo, hi = mean_ci(x)
    fig, ax = plt.subplots(figsize=(10.5, 5))
    sns.histplot(x, kde=True, ax=ax, color="#9ecae1", alpha=.85)
    ax.axvline(mu0, color="#d9534f", ls="--", lw=2.5,
               label=f"Benchmark H0 = {mu0:,.2f}{unit}")
    ax.axvline(x.mean(), color="#0b5394", lw=2.5,
               label=f"Sample mean = {x.mean():,.2f}{unit}")
    ax.errorbar(x.mean(), ax.get_ylim()[1] * .92,
                xerr=[[x.mean() - lo], [hi - x.mean()]],
                fmt="o", color="#0b5394", capsize=8, lw=2,
                label="95% CI of the mean")
    ax.set_title(f"{variable} versus the benchmark")
    ax.set_xlabel(f"{variable} ({unit})" if unit else variable)
    ax.set_ylabel("Count"); ax.legend(fontsize=10)
    save_fig(fig, figname)


def main() -> None:
    banner("LAB 02 — ONE-SAMPLE t-TEST",
           "Week 4 · Day 1 | Mid-Morning | Comparing a sample to a standard")
    heart, churn, htn = load_heart(False), load_churn(False), load_htn(False)

    section("CASE A — CLINICAL: IS MEAN CHOLESTEROL DIFFERENT FROM 200 mg/dL?",
            "200 mg/dL is the classic borderline-high total cholesterol line")
    chol = heart["Chol"].dropna()
    print_descriptives({"Chol (mg/dL)": chol})
    check_normality(chol, "Chol", figname="lab02_normality_chol.png")
    plot_vs_benchmark(chol, 200, "Total Cholesterol", "mg/dL",
                      "lab02_caseA_chol.png")
    one_sample_report(chol, 200, "Chol", "Two-tailed clinical benchmark",
                      alternative="two-sided", unit=" mg/dL")

    section("CASE B — BUSINESS: IS CUSTOMER SATISFACTION BELOW THE 75% TARGET?",
            "churn_detection_data.csv | satisfaction_score is on a 0-1 scale")
    sat = churn["satisfaction_score"].dropna()
    print_descriptives({"satisfaction_score": sat})
    check_normality(sat, "satisfaction_score",
                    figname="lab02_normality_satisfaction.png")
    plot_vs_benchmark(sat, 0.75, "Customer Satisfaction", "",
                      "lab02_caseB_satisfaction.png")
    one_sample_report(sat, 0.75, "satisfaction_score",
                      "One-tailed: below the contractual 75% target",
                      alternative="less")

    section("CASE C — SKEWED DATA: MEAN ACCOUNT BALANCE vs 150,000 PLAN FIGURE",
            "When normality fails: CLT rescue + non-parametric cross-check")
    bal = churn["account_balance"].dropna()
    print_descriptives({"account_balance": bal})
    check_normality(bal, "account_balance",
                    figname="lab02_normality_balance.png")
    out = one_sample_report(bal, 150_000, "account_balance",
                            "Two-tailed, skewed outcome", unit="")
    w_p = stats.wilcoxon(bal - 150_000).pvalue
    print(f"   CROSS-CHECK Wilcoxon signed-rank p = {w_p:.6g} "
          f"-> {'agrees' if (w_p < ALPHA) == (out['p'] < ALPHA) else 'DISAGREES'} "
          f"with the t-test decision")

    section("CASE D — HYPERTENSION SCREENING: RESTING BP vs 130 mmHg",
            "Uses htn_dat.csv when available, otherwise Heart.csv RestBP")
    if htn is not None:
        cand = [c for c in htn.columns
                if any(k in c.lower() for k in ("bp", "pressure", "syst"))]
        if cand:
            col = cand[0]
            bp = pd.to_numeric(htn[col], errors="coerce").dropna()
            note(f"htn_dat.csv detected; using column '{col}'")
        else:
            bp = heart["RestBP"].dropna()
            note("No BP-like column found in htn_dat.csv; using Heart.RestBP")
    else:
        bp = heart["RestBP"].dropna()
    check_normality(bp, "RestBP", figname="lab02_normality_restbp.png")
    one_sample_report(bp, 130, "RestBP",
                      "One-tailed: above the 130 mmHg Stage-1 threshold",
                      alternative="greater", unit=" mmHg")


if __name__ == "__main__":
    main()