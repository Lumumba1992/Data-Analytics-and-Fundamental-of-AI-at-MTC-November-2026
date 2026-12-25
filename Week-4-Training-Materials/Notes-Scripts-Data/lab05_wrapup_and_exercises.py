"""
===============================================================================
 WEEK 4 · DAY 1 — LAB 05 (LATE AFTERNOON)
 Q&A, INTERPRETING OUTPUT & TRANSLATING p-VALUES INTO RECOMMENDATIONS
===============================================================================
"""

import pandas as pd

from session_utils import (ALPHA, OUT_DIR, banner, section, note,
                           save_results, RESULTS)


def summarise() -> pd.DataFrame:
    df = pd.DataFrame(RESULTS) if RESULTS else None
    if df is None or df.empty:  # FIXED: removed ()
        path = OUT_DIR / "results_day1.csv"
        if not path.exists():
            note("No results found. Run `python run_all.py` first.")
            return pd.DataFrame()
        df = pd.read_csv(path)

    section("SESSION RESULTS REGISTER — EVERY TEST RUN TODAY",
            "One row per test: this is your reproducibility audit trail")
    cols = [c for c in ["lab", "test", "variable", "p_value",
                        "effect_size_d", "effect_magnitude", "significant"]
            if c in df.columns]
    print(df[cols].to_string(index=False))

    sig = df[df["significant"] == True] if "significant" in df else df.iloc[:0]
    print(f"\n   Tests run: {len(df)} | significant at alpha={ALPHA}: {len(sig)}")
    return df


def write_report(df: pd.DataFrame) -> None:
    if df.empty:
        return
    lines = [
        "# Week 4 · Day 1 — Hypothesis Testing & Comparing Means",
        "## Mediacrest Training College | Data Analysis & AI Fundamentals",
        "",
        f"Significance level used throughout: **alpha = {ALPHA}**",
        "",
        "### Results",
        "",
        df.to_string(index=False),
        "",
        "### Interpretation rules applied",
        "- Reject H0 when p < alpha; otherwise report *insufficient evidence*.",
        "- Every conclusion is accompanied by an effect size (Cohen's d) and a confidence interval.",
        "",
        "### Caveats before any business action",
        "1. Observational data -> association, not causation.",
        "2. Inferred churn column semantics must be validated by the data owner.",
        "3. Statistical significance != commercial materiality."]
    path = OUT_DIR / "day1_summary_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n   [REPORT] written -> {path}")


def exercises() -> None:
    section("GRADED PRACTICE EXERCISES (30 minutes, pairs)",
            "Use the helper functions; submit a one-paragraph recommendation each")
    tasks = [
        ("E1 · One-sample",
         "Heart.csv: is mean RestBP different from 120 mmHg (normal)? "
         "Report t, df, p, 95% CI, d. Then justify a one- or two-tailed choice."),
        ("E2 · Independent",
         "churn: does account_balance differ by account_type for "
         "Savings vs Current ONLY? Use Welch + Mann-Whitney."),
        ("E3 · Design judgement",
         "For each, choose paired or unpaired and defend it: (a) same customers "
         "before/after a fee change; (b) two random customer samples in two "
         "cities; (c) matched patients on age and sex."),
    ]
    for title, body in tasks:
        print(f"\n   {title}\n      {body}")


def bridge_to_day2() -> None:
    section("PREVIEW — WHAT CHANGES ON DAY 2")
    for t in ["Churn (Yes/No) vs account_type: both categorical -> CHI-SQUARE.",
              "Comparing 3+ group means -> F-TEST / ANOVA.",
              "Strength and direction of relationships -> CORRELATION.",
              "Machine Learning stays in WEEK 5: this week is about INFERENCE."]:
        print(f"   -> {t}")


def main() -> None:
    banner("LAB 05 — WRAP-UP, INTERPRETATION & BUSINESS RECOMMENDATIONS",
           "Week 4 · Day 1 | Late Afternoon | Q&A")
    df = summarise()
    exercises()
    bridge_to_day2()
    write_report(df)
    section("END OF DAY 1")
    print("   Deliverables in outputs/: results_day1.csv, "
          "day1_summary_report.md, figures/*.png")
    print("   Tomorrow: Chi-square, F-test and Correlational Analysis.")


if __name__ == "__main__":
    main()