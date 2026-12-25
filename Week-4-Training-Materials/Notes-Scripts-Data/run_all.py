"""
===============================================================================
 WEEK 4 · DAY 1 — MASTER RUNNER
 Runs all five labs in teaching order and saves the consolidated results.
 USAGE : python run_all.py
===============================================================================
"""

from session_utils import banner, load_all, save_results
import lab01_hypothesis_foundations as lab01
import lab02_one_sample_ttest as lab02
import lab03_independent_samples_ttest as lab03
import lab04_paired_samples_ttest as lab04
import lab05_wrapup_and_exercises as lab05


def main() -> None:
    banner("MEDIACREST TRAINING COLLEGE — DATA ANALYSIS & AI FUNDAMENTALS",
           "Week 4 · Day 1 | Hypothesis Testing & Comparing Means | Full Run")
    load_all(verbose=True)          # one shared data-quality briefing
    for lab in (lab01, lab02, lab03, lab04):
        lab.main()
    save_results()                  # writes outputs/results_day1.csv
    lab05.main()                    # summary, cheat sheet, exercises, report


if __name__ == "__main__":
    main()