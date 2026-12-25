"""
===============================================================================
 WEEK 4 · DAY 1 — LAB 03 (AFTERNOON SESSION, PART 1)
 TWO-SAMPLE t-TEST : INDEPENDENT / UNPAIRED
===============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from session_utils import (ALPHA, banner, section, note, save_fig, load_heart,
                           load_churn, print_descriptives, check_normality,
                           mean_ci, cohens_d_ind, interpret_d, decision,
                           log_result)


def independent_t_report(a, b, label_a: str, label_b: str, variable: str,
                         context: str, alternative: str = "two-sided",
                         unit: str = "", alpha: float = ALPHA) -> dict:
    a = pd.Series(a).dropna().astype(float)
    b = pd.Series(b).dropna().astype(float)

    section(f"INDEPENDENT t-TEST : {variable} — {label_a} vs {label_b}", context)
    print_descriptives({f"{label_a}": a, f"{label_b}": b})

    lev_stat, lev_p = stats.levene(a, b, center="median")
    equal_var = lev_p >= alpha
    print(f"\n   Levene's test (equal variances): W = {lev_stat:.4f}, "
          f"p = {lev_p:.6g}")
    print(f"      -> {'variances comparable' if equal_var else 'variances UNEQUAL'}"
          f" -> using {'Student t' if equal_var else 'Welch t'}")

    res = stats.ttest_ind(a, b, equal_var=equal_var, alternative=alternative)
    welch = stats.ttest_ind(a, b, equal_var=False, alternative=alternative)
    t_stat, p = float(res.statistic), float(res.pvalue)
    df = float(res.df)
    diff = a.mean() - b.mean()
    d = cohens_d_ind(a, b)

    se_diff = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    crit = stats.t.ppf(1 - alpha / 2, welch.df)
    diff_lo, diff_hi = diff - crit * se_diff, diff + crit * se_diff

    print(f"\n   H0 : mu({label_a}) = mu({label_b})")
    print(f"   Ha : {alternative}")
    print(f"   Mean difference ({label_a} - {label_b}) = {diff:+,.4f}{unit}")
    print(f"   t({df:.2f}) = {t_stat:.4f} | p-value = {p:.6g}")
    print(f"   95% CI for the DIFFERENCE : [{diff_lo:+,.4f}, {diff_hi:+,.4f}]")
    print(f"   Cohen's d = {d:.3f} ({interpret_d(d)} effect)")
    print(f"   DECISION : {decision(p, alpha)}")

    if p < alpha:
        higher = label_a if diff > 0 else label_b
        print(f"   BUSINESS READING : {higher} shows a statistically higher "
              f"mean {variable} (gap {abs(diff):,.4f}{unit}, "
              f"{interpret_d(d)} effect).")
    else:
        print(f"   BUSINESS READING : no reliable evidence of a {variable} "
              f"gap between {label_a} and {label_b}.")

    mw_p = stats.mannwhitneyu(a, b, alternative=alternative).pvalue
    print(f"   CROSS-CHECK Mann-Whitney U p = {mw_p:.6g}")

    log_result(lab="Lab03", test="Independent t", variable=variable,
               group_a=label_a, group_b=label_b, n_a=a.size, n_b=b.size,
               mean_a=a.mean(), mean_b=b.mean(), mean_diff=diff,
               equal_var=equal_var, levene_p=lev_p, t=t_stat, df=df,
               p_value=p, welch_p=float(welch.pvalue),
               diff_ci_low=diff_lo, diff_ci_high=diff_hi,
               effect_size_d=d, effect_magnitude=interpret_d(d),
               mannwhitney_p=float(mw_p), significant=p < alpha)
    return {"t": t_stat, "p": p, "d": d, "diff": diff,
            "diff_ci": (diff_lo, diff_hi)}


def plot_groups(df: pd.DataFrame, value: str, group: str,
                title: str, figname: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=df, x=group, y=value, ax=axes[0], palette="Set2")
    sns.stripplot(data=df, x=group, y=value, ax=axes[0],
                  color="black", alpha=.35, jitter=.22, size=3)
    axes[0].set_title(f"{value} by {group} — spread & outliers")

    stats_tbl = (df.groupby(group)[value]
                 .agg(["mean", "count", "sem"]).reset_index())
    axes[1].errorbar(stats_tbl[group].astype(str), stats_tbl["mean"],
                     yerr=stats_tbl["sem"] * 1.96, fmt="o", ms=10,
                     capsize=10, lw=2, color="#0b5394")
    axes[1].set_title("Group means with 95% confidence intervals")
    axes[1].set_ylabel(f"Mean {value}")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    save_fig(fig, figname)


def main() -> None:
    banner("LAB 03 — INDEPENDENT (UNPAIRED) TWO-SAMPLE t-TEST",
           "Week 4 · Day 1 | Afternoon Part 1 | Comparing separate groups")
    heart, churn = load_heart(False), load_churn(False)

    section("CASE A — DO MALE AND FEMALE CUSTOMERS DIFFER IN SATISFACTION?",
            "churn_detection_data.csv | independent groups, one row/customer")
    male = churn.loc[churn["gender"] == "Male", "satisfaction_score"]
    female = churn.loc[churn["gender"] == "Female", "satisfaction_score"]
    check_normality(male, "satisfaction | Male",
                    figname="lab03_normality_male.png")
    check_normality(female, "satisfaction | Female",
                    figname="lab03_normality_female.png")
    plot_groups(churn.dropna(subset=["satisfaction_score", "gender"]),
                "satisfaction_score", "gender",
                "Customer Satisfaction by Gender",
                "lab03_caseA_gender_satisfaction.png")
    independent_t_report(
        male, female, "Male", "Female", "satisfaction_score",
        "Two-tailed: any gender gap in satisfaction")

    section("CASE B — DO CHURNED AND RETAINED CUSTOMERS HOLD DIFFERENT BALANCES?",
            "churn_flag is an ASSUMED target — confirm before acting on it")
    plot_groups(churn.dropna(subset=["account_balance", "churn_label"]),
                "account_balance", "churn_label",
                "Account Balance by Churn Status",
                "lab03_caseB_balance_churn.png")
    independent_t_report(
        churn.loc[churn["churn_flag"] == 1, "account_balance"],
        churn.loc[churn["churn_flag"] == 0, "account_balance"],
        "Churned", "Retained", "account_balance",
        "Two-tailed: balance gap by churn status")

    section("CASE C — DOES MAXIMUM HEART RATE DIFFER BY HEART-DISEASE STATUS?",
            "Heart.csv | AHD = angiographic heart disease (Yes/No)")
    plot_groups(heart.dropna(subset=["MaxHR", "AHD"]), "MaxHR", "AHD",
                "Maximum Heart Rate Achieved by AHD Status",
                "lab03_caseC_maxhr_ahd.png")
    independent_t_report(
        heart.loc[heart["ahd"] == 1, "MaxHR"],
        heart.loc[heart["ahd"] == 0, "MaxHR"],
        "AHD Yes", "AHD No", "MaxHR",
        "Two-tailed: exercise capacity gap", unit=" bpm")

    section("CASE D — DOES CHOLESTEROL DIFFER BETWEEN MALE AND FEMALE PATIENTS?",
            "Heart.csv | Sex: 1 = Male, 0 = Female")
    plot_groups(heart.dropna(subset=["Chol", "sex_label"]), "Chol",
                "sex_label", "Total Cholesterol by Sex",
                "lab03_caseD_chol_sex.png")
    independent_t_report(
        heart.loc[heart["Sex"] == 1, "Chol"],
        heart.loc[heart["Sex"] == 0, "Chol"],
        "Male", "Female", "Chol",
        "Two-tailed: cholesterol gap by sex", unit=" mg/dL")


if __name__ == "__main__":
    main()