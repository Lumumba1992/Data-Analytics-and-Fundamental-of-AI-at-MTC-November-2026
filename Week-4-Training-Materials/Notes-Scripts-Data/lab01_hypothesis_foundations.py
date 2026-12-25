"""
===============================================================================
 WEEK 4 · DAY 1 — LAB 01 (MORNING SESSION)
 INTRODUCTION TO HYPOTHESIS TESTING
===============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from session_utils import (ALPHA, SEED, banner, section, note, save_fig,
                           load_churn, load_heart, mean_ci, rng)


def frame_hypotheses() -> None:
    section("1.1  FROM BUSINESS QUESTION TO STATISTICAL HYPOTHESES",
            "Every test starts with a claim we are willing to disprove")

    cases = [
        ("Bank: is average customer satisfaction below the 75% service target?",
         "H0: mu(satisfaction) = 0.75", "Ha: mu(satisfaction) < 0.75",
         "One-sample t-test (one-tailed)"),
        ("Clinic: does mean cholesterol differ from the 200 mg/dL borderline?",
         "H0: mu(Chol) = 200", "Ha: mu(Chol) != 200",
         "One-sample t-test (two-tailed)"),
        ("Marketing: do male and female customers differ in satisfaction?",
         "H0: mu(Male) = mu(Female)", "Ha: mu(Male) != mu(Female)",
         "Independent-samples t-test"),
        ("Ops: did the campaign raise daily sales?",
         "H0: mu(post - pre) = 0", "Ha: mu(post - pre) > 0",
         "Paired-samples t-test (one-tailed)"),
    ]
    for q, h0, ha, test in cases:
        print(f"\n   BUSINESS QUESTION : {q}")
        print(f"   NULL       {h0}")
        print(f"   ALTERNATIVE {ha}")
        print(f"   TEST        {test}")

    note("H0 is the 'nothing special is happening' claim. We never 'prove' H0; "
         "we only fail to reject it — like 'not guilty', not 'innocent'.")


def demo_clt(churn: pd.DataFrame) -> None:
    section("1.2  SAMPLING DISTRIBUTION & THE CENTRAL LIMIT THEOREM",
            "Why we can use a t-test even on skewed money data")

    pop = churn["account_balance"].dropna().values
    print(f"   Population proxy: n={pop.size}, mean={pop.mean():,.0f}, "
          f"skew={stats.skew(pop):.2f}  <-- strongly right-skewed")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    sns.histplot(pop, bins=40, ax=axes[0], color="#888888")
    axes[0].set_title("Population: Account Balance\n(skewed)")
    axes[0].set_xlabel("Balance")

    for ax, n in zip(axes[1:], [5, 50]):
        means = np.array([rng.choice(pop, n, replace=False).mean()
                          for _ in range(2000)])
        sns.histplot(means, kde=True, ax=ax, color="#2b7bba")
        ax.set_title(f"Sampling distribution of the mean\nn = {n} "
                     f"(skew={stats.skew(means):.2f})")
        ax.set_xlabel("Sample mean")

    fig.suptitle("Central Limit Theorem: sample means become normal as n grows",
                 fontsize=15, fontweight="bold")
    save_fig(fig, "lab01_clt_account_balance.png")
    note("Rule of thumb: n >= 30 per group makes the t-test robust to "
         "non-normality. Below that, check normality seriously.")


def demo_pvalue(heart: pd.DataFrame) -> None:
    section("1.3  THE p-VALUE, VISUALISED",
            "P(data this extreme or more | H0 is true) — NOT P(H0 is true)")

    chol = heart["Chol"].dropna()
    mu0, n = 200.0, chol.size
    t_obs = (chol.mean() - mu0) / stats.sem(chol)
    df = n - 1
    p_two = 2 * stats.t.sf(abs(t_obs), df)

    print(f"   Sample: n={n}, mean={chol.mean():.2f} mg/dL, "
          f"sd={chol.std(ddof=1):.2f}")
    print(f"   H0: mu = {mu0}  ->  t = {t_obs:.3f}, df = {df}, p = {p_two:.5f}")

    grid = np.linspace(-5, 5, 1200)
    dens = stats.t.pdf(grid, df)
    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax.plot(grid, dens, color="#333333", lw=2,
            label=f"Null distribution: t with df={df}")
    ax.fill_between(grid, dens, where=(grid >= abs(t_obs)),
                    color="#d9534f", alpha=.65, label="Upper tail")
    ax.fill_between(grid, dens, where=(grid <= -abs(t_obs)),
                    color="#d9534f", alpha=.65)
    ax.axvline(t_obs, color="#0b5394", ls="--", lw=2,
               label=f"Observed t = {t_obs:.2f}")
    ax.set_title("Where does our sample sit if H0 were true?")
    ax.set_xlabel("t statistic"); ax.set_ylabel("Density")
    ax.legend(fontsize=10)
    fig.suptitle(f"Two-tailed p-value = {p_two:.5f}  (shaded area)",
                 fontsize=14, fontweight="bold")
    save_fig(fig, "lab01_pvalue_visual.png")

    lo, hi = mean_ci(chol)
    print(f"   95% CI for the mean: [{lo:.2f}, {hi:.2f}] mg/dL")
    print(f"   Does the CI contain {mu0}? "
          f"{'YES' if lo <= mu0 <= hi else 'NO'}  "
          f"<- must agree with the two-tailed test at alpha={ALPHA}")
    note("A p-value is NOT the probability that H0 is true, NOT the size of "
         "the effect, and NOT the probability the result will replicate.")


def demo_errors_and_power(heart: pd.DataFrame, n_sims: int = 4000) -> None:
    section("1.4  TYPE I ERROR, TYPE II ERROR AND POWER",
            f"Monte Carlo experiment: {n_sims:,} repeated studies (seed={SEED})")

    chol = heart["Chol"].dropna().values
    mu_true, sd_true = chol.mean(), chol.std(ddof=1)
    n = 30

    def rejection_rate(mu0: float, true_shift: float = 0.0) -> float:
        hits = 0
        for _ in range(n_sims):
            s = rng.normal(mu_true + true_shift, sd_true, n)
            if stats.ttest_1samp(s, mu0).pvalue < ALPHA:
                hits += 1
        return hits / n_sims

    type_I = rejection_rate(mu_true)
    power_small = rejection_rate(mu_true, 5)
    power_medium = rejection_rate(mu_true, 15)

    print(f"   H0 true  (mu = {mu_true:.1f})         -> rejection rate "
          f"{type_I:.3f}   = Type I error rate (target alpha = {ALPHA})")
    print(f"   H0 false by  5 mg/dL          -> rejection rate "
          f"{power_small:.3f}   = POWER   (Type II error = {1-power_small:.3f})")
    print(f"   H0 false by 15 mg/dL          -> rejection rate "
          f"{power_medium:.3f}   = POWER   (Type II error = {1-power_medium:.3f})")

    fig, ax = plt.subplots(figsize=(9.5, 5))
    labels = ["Type I error\n(H0 true)", "Power\n(true diff = 5)",
              "Power\n(true diff = 15)"]
    vals = [type_I, power_small, power_medium]
    bars = ax.bar(labels, vals, color=["#d9534f", "#f0ad4e", "#5cb85c"])
    ax.axhline(ALPHA, ls="--", color="black", label=f"alpha = {ALPHA}")
    ax.axhline(0.80, ls=":", color="green", label="conventional power = 0.80")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + .02, f"{v:.2f}",
                ha="center", fontweight="bold")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Proportion of studies rejecting H0")
    ax.set_title("Errors and Power under Repeated Sampling (n = 30 per study)")
    ax.legend(fontsize=10)
    save_fig(fig, "lab01_errors_power.png")


def demo_ci_coverage(heart: pd.DataFrame, n_sims: int = 200) -> None:
    section("1.5  CONFIDENCE INTERVALS — THE MEANING OF 95%",
            "The interval is random; the population mean is fixed")

    chol = heart["Chol"].dropna().values
    mu, sd, n = chol.mean(), chol.std(ddof=1), 25
    crit = stats.t.ppf(1 - ALPHA / 2, n - 1)

    fig, ax = plt.subplots(figsize=(10.5, 7))
    covered = 0
    for i in range(n_sims):
        s = rng.normal(mu, sd, n)
        m, se = s.mean(), stats.sem(s)
        lo, hi = m - crit * se, m + crit * se
        ok = lo <= mu <= hi
        covered += ok
        if i < 60:
            ax.plot([lo, hi], [i, i], lw=2,
                    color="#5cb85c" if ok else "#d9534f")
            ax.plot(m, i, "o", ms=3, color="#333333")
    ax.axvline(mu, color="black", lw=2, label=f"True mean = {mu:.1f}")
    ax.set_xlabel("Cholesterol (mg/dL)"); ax.set_ylabel("Study number")
    ax.set_title(f"60 of {n_sims} simulated 95% CIs\n"
                 f"Coverage across all {n_sims}: {covered/n_sims:.1%} "
                 f"(red = missed the true mean)")
    ax.legend(fontsize=10)
    save_fig(fig, "lab01_ci_coverage.png")
    print(f"   Empirical coverage = {covered/n_sims:.3f} (nominal 0.95)")


def main() -> None:
    banner("LAB 01 — FOUNDATIONS OF HYPOTHESIS TESTING",
           "Week 4 · Day 1 | Morning Session | Mediacrest Training College")
    heart, churn = load_heart(verbose=False), load_churn(verbose=False)
    frame_hypotheses()
    demo_clt(churn)
    demo_pvalue(heart)
    demo_errors_and_power(heart)
    demo_ci_coverage(heart)
    section("LAB 01 — KEY TAKEAWAYS")
    for t in ["State H0 and Ha BEFORE looking at the data.",
              "alpha is your tolerance for false alarms; choose it in advance.",
              "p < alpha -> reject H0. p >= alpha -> insufficient evidence.",
              "Always report effect size and a confidence interval, not just p.",
              "Statistical significance is not business importance."]:
        print(f"   * {t}")


if __name__ == "__main__":
    main()