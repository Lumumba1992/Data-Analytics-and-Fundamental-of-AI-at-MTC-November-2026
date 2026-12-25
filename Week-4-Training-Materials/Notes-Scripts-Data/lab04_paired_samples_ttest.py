"""
===============================================================================
 WEEK 4 · DAY 1 — LAB 04 (AFTERNOON SESSION, PART 2)
 TWO-SAMPLE t-TEST : PAIRED / DEPENDENT
===============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from session_utils import (ALPHA, SEED, banner, section, note, save_fig,
                           load_heart, load_htn, print_descriptives,
                           check_normality, mean_ci, cohens_d_paired,
                           interpret_d, decision, log_result, rng)


def paired_t_report(pre, post, variable: str, context: str,
                    label_pre: str = "Pre", label_post: str = "Post",
                    alternative: str = "two-sided", unit: str = "",
                    alpha: float = ALPHA) -> dict:
    pre = pd.Series(pre).astype(float).reset_index(drop=True)
    post = pd.Series(post).astype(float).reset_index(drop=True)
    ok = pre.notna() & post.notna()
    pre, post = pre[ok], post[ok]
    diff = post - pre
    n = diff.size
    df = n - 1

    section(f"PAIRED t-TEST : {variable}", context)
    print_descriptives({label_pre: pre, label_post: post,
                        "Difference (post - pre)": diff})
    print(f"   Pairs analysed : {n}   |   correlation({label_pre},{label_post})"
          f" = {stats.pearsonr(pre, post).statistic:.3f}")

    check_normality(diff, f"differences of {variable}",
                    figname=f"lab04_normality_diff_{variable.replace(' ', '_')}.png")

    res = stats.ttest_rel(post, pre, alternative=alternative)
    t_stat, p = float(res.statistic), float(res.pvalue)
    d = cohens_d_paired(pre, post)
    lo, hi = mean_ci(diff, alpha)

    print(f"\n   H0 : mu(difference) = 0")
    print(f"   Ha : mu(difference) {alternative}")
    print(f"   Mean change = {diff.mean():+,.4f}{unit} "
          f"(sd of change = {diff.std(ddof=1):,.4f})")
    print(f"   t({df}) = {t_stat:.4f} | p-value = {p:.6g}")
    print(f"   95% CI for the mean change : [{lo:+,.4f}, {hi:+,.4f}]")
    print(f"   Cohen's d (paired) = {d:.3f} ({interpret_d(d)} effect)")
    print(f"   DECISION : {decision(p, alpha)}")

    if p < alpha:
        verb = "increased" if diff.mean() > 0 else "decreased"
        print(f"   BUSINESS READING : {variable} statistically {verb} by "
              f"{abs(diff.mean()):,.4f}{unit} on average.")
    else:
        print(f"   BUSINESS READING : no statistically reliable change in "
              f"{variable}; the observed shift is within noise.")

    w_p = stats.wilcoxon(diff, alternative=alternative).pvalue
    print(f"   CROSS-CHECK Wilcoxon signed-rank p = {w_p:.6g}")

    log_result(lab="Lab04", test="Paired t", variable=variable,
               n_pairs=n, mean_pre=pre.mean(), mean_post=post.mean(),
               mean_change=diff.mean(), t=t_stat, df=df, p_value=p,
               change_ci_low=lo, change_ci_high=hi, effect_size_d=d,
               effect_magnitude=interpret_d(d), wilcoxon_p=float(w_p),
               significant=p < alpha)
    return {"t": t_stat, "p": p, "d": d, "mean_change": diff.mean(),
            "ci": (lo, hi), "diff": diff, "pre": pre, "post": post}


def plot_paired(pre, post, diff, variable: str, label_pre: str,
                label_post: str, figname: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    sns.boxplot(data=pd.DataFrame({label_pre: pre, label_post: post}),
                ax=axes[0], palette="Set2")
    axes[0].set_title(f"{label_pre} vs {label_post}")

    idx = np.arange(len(pre))
    show = idx if len(idx) <= 60 else rng.choice(idx, 60, replace=False)
    for i in show:
        axes[1].plot([0, 1], [pre.iloc[i], post.iloc[i]],
                     marker="o", alpha=.35, color="#2b7bba")
    axes[1].plot([0, 1], [pre.mean(), post.mean()], marker="s", ms=11,
                 lw=4, color="#d9534f", label="Mean")
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels([label_pre, label_post])
    axes[1].set_title("Each line = one unit (pairing visible)")
    axes[1].legend(fontsize=10)

    sns.histplot(diff, kde=True, ax=axes[2], color="#5cb85c")
    axes[2].axvline(0, color="black", ls="--", lw=2, label="H0: no change")
    axes[2].axvline(diff.mean(), color="#d9534f", lw=2,
                    label=f"Mean change = {diff.mean():+.2f}")
    axes[2].set_title("Distribution of the differences")
    axes[2].legend(fontsize=10)

    fig.suptitle(f"Paired Analysis Diagnostics — {variable}",
                 fontsize=15, fontweight="bold")
    save_fig(fig, figname)


def make_campaign_sales(n_days: int = 30) -> pd.DataFrame:
    traffic = rng.normal(0, 550, n_days)
    pre = 4800 + traffic + rng.normal(0, 180, n_days)
    post = pre + 250 + rng.normal(0, 200, n_days)
    return pd.DataFrame({"day": np.arange(1, n_days + 1),
                         "sales_pre": pre.round(2),
                         "sales_post": post.round(2)})


def main() -> None:
    banner("LAB 04 — PAIRED (DEPENDENT) TWO-SAMPLE t-TEST",
           "Week 4 · Day 1 | Afternoon Part 2 | Same units measured twice")
    heart, htn = load_heart(False), load_htn(False)

    section("CASE A — ACHIEVED MaxHR vs AGE-PREDICTED MaxHR (220 - Age)",
            "Two values per patient -> genuinely paired, no simulation needed")
    sub = heart.dropna(subset=["MaxHR", "Age"]).reset_index(drop=True)
    out_a = paired_t_report(sub["predicted_maxhr"], sub["MaxHR"],
                            "Heart rate reserve",
                            "Two-tailed: do patients reach their predicted max?",
                            label_pre="Predicted (220-Age)",
                            label_post="Achieved MaxHR", unit=" bpm")
    plot_paired(out_a["pre"], out_a["post"], out_a["diff"],
                "Heart rate reserve", "Predicted", "Achieved",
                "lab04_caseA_maxhr_paired.png")

    section("CASE B — DID THE MARKETING CAMPAIGN INCREASE DAILY SALES?",
            "*** SYNTHETIC TEACHING DATA (seed=%d) ***" % SEED)
    camp = make_campaign_sales(30)
    print(camp.head(10).to_string(index=False))
    out_b = paired_t_report(camp["sales_pre"], camp["sales_post"],
                            "Daily sales",
                            "One-tailed: campaign INCREASED sales",
                            label_pre="Pre-campaign", label_post="Post-campaign",
                            alternative="greater", unit=" USD")
    plot_paired(out_b["pre"], out_b["post"], out_b["diff"],
                "Daily sales (synthetic)", "Pre", "Post",
                "lab04_caseB_campaign_paired.png")


if __name__ == "__main__":
    main()