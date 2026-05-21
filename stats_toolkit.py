"""
stats_toolkit.py
================
Python T-Test Statistical Toolkit
Course: Advanced Statistical Methods & Programming
Authors: Kavin Ganapathy, Keethana Kumbar, Syed Margoobul
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from tabulate import tabulate


# ---------------------------------------------------------------------------
# Core Statistical Engine
# ---------------------------------------------------------------------------

class StatsToolkit:
    """
    A reusable toolkit for running one-sample, independent two-sample,
    and paired t-tests with automated assumption checks, reporting, and
    visualisation.

    Parameters
    ----------
    alpha : float
        Significance level (default 0.05).
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        sns.set_theme(style="whitegrid")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _print_table(self, title: str, metrics: dict) -> None:
        """Print a formatted results table."""
        print(f"\n=== {title} ===")
        print(tabulate(metrics.items(), headers=["Metric", "Value"], tablefmt="fancy_grid"))

    def _generate_conclusion(self, p_value: float, test_name: str, context: str = "") -> None:
        """Print an automated plain-English interpretation of the result."""
        rejected = p_value < self.alpha
        decision = "Reject H0" if rejected else "Fail to Reject H0"

        conclusion = f"Conclusion Decision: {decision}.\n"
        if rejected:
            conclusion += (
                f"At a significance level of α = {self.alpha}, the p-value ({p_value:.4f}) "
                f"is less than α. There is strong statistical evidence to suggest a "
                f"significant difference {context}."
            )
        else:
            conclusion += (
                f"At a significance level of α = {self.alpha}, the p-value ({p_value:.4f}) "
                f"is greater than α. We do not have sufficient evidence to suggest a "
                f"significant difference {context}."
            )

        print("\n=== Automated Interpretation ===")
        print(conclusion)
        print("=" * 40)

    # ------------------------------------------------------------------
    # 1. One-Sample t-Test
    # ------------------------------------------------------------------

    def one_sample_ttest(self, data, pop_mean: float, label: str = "Sample Data") -> None:
        """
        Perform a one-sample t-test.

        Parameters
        ----------
        data     : array-like — sample observations
        pop_mean : float      — hypothesised population mean (H0 value)
        label    : str        — x-axis label for the histogram
        """
        data = np.dropna(data) if hasattr(data, "dropna") else np.array(data)[~np.isnan(data)]
        n = len(data)
        sample_mean = np.mean(data)

        # Normality check
        shapiro_stat, shapiro_p = stats.shapiro(data)
        print("\n--- Assumption Check (Normality) ---")
        print(f"Shapiro-Wilk Test: Stat={shapiro_stat:.4f}, p-value={shapiro_p:.4f}")
        if shapiro_p < self.alpha:
            print("WARNING: Data may violate the normality assumption.")
        else:
            print("OK: Normality assumption holds.")

        # Test
        t_stat, p_val = stats.ttest_1samp(data, pop_mean)
        df = n - 1
        ci = stats.t.interval(1 - self.alpha, df, loc=sample_mean, scale=stats.sem(data))

        # Report
        metrics = {
            "Null Hypothesis (H0)":       f"μ = {pop_mean}",
            "Alternative Hypothesis (Ha)": f"μ ≠ {pop_mean}",
            "Sample Size (n)":             n,
            "Sample Mean":                 f"{sample_mean:.4f}",
            "Mean Difference":             f"{sample_mean - pop_mean:.4f}",
            "t-statistic":                 f"{t_stat:.4f}",
            "Degrees of Freedom (df)":     df,
            "p-value":                     f"{p_val:.4f}",
            "95% CI":                      f"({ci[0]:.4f}, {ci[1]:.4f})",
            "Decision":                    "Reject H0" if p_val < self.alpha else "Fail to Reject H0",
        }
        self._print_table("One-Sample t-Test Results", metrics)
        self._generate_conclusion(
            p_val, "One-Sample t-Test",
            f"between the sample mean and the hypothesized mean ({pop_mean})"
        )

        # Plot
        plt.figure(figsize=(8, 5))
        sns.histplot(data, kde=True, color="skyblue", bins=10)
        plt.axvline(pop_mean,    color="red",   linestyle="--", linewidth=2, label=f"Hypothesized Mean ({pop_mean})")
        plt.axvline(sample_mean, color="green", linestyle="-",  linewidth=2, label=f"Sample Mean ({sample_mean:.2f})")
        plt.title("One-Sample t-Test: Data Distribution vs Hypothesized Mean")
        plt.xlabel(label)
        plt.ylabel("Frequency")
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # 2. Independent Two-Sample t-Test
    # ------------------------------------------------------------------

    def independent_ttest(self, g1, g2, label1: str = "Group 1", label2: str = "Group 2") -> None:
        """
        Perform an independent two-sample t-test (Welch's correction applied
        automatically when Levene's test indicates unequal variances).

        Parameters
        ----------
        g1, g2         : array-like — observations for each group
        label1, label2 : str        — group labels for plots and output
        """
        g1 = np.array(g1)[~np.isnan(g1)]
        g2 = np.array(g2)[~np.isnan(g2)]

        # Assumption checks
        _, p_norm1  = stats.shapiro(g1)
        _, p_norm2  = stats.shapiro(g2)
        _, p_levene = stats.levene(g1, g2)

        print("\n--- Assumption Checks ---")
        print(f"Normality (Shapiro) -> {label1}: p={p_norm1:.4f}, {label2}: p={p_norm2:.4f}")
        equal_vars = p_levene >= self.alpha
        print(f"Equal Variance (Levene): p={p_levene:.4f} -> Equal Variances: {equal_vars}")

        # Test
        t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=equal_vars)

        n1, n2       = len(g1), len(g2)
        mean1, mean2 = np.mean(g1), np.mean(g2)
        mean_diff    = mean1 - mean2

        if equal_vars:
            df        = n1 + n2 - 2
            pooled_se = np.sqrt(stats.sem(g1) ** 2 + stats.sem(g2) ** 2)
        else:
            # Welch-Satterthwaite degrees of freedom
            v1, v2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
            df        = ((v1 / n1 + v2 / n2) ** 2) / (
                ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
            )
            pooled_se = np.sqrt(v1 / n1 + v2 / n2)

        ci = stats.t.interval(1 - self.alpha, df, loc=mean_diff, scale=pooled_se)

        # Report
        metrics = {
            "Null Hypothesis (H0)":       "μ1 = μ2",
            "Alternative Hypothesis (Ha)": "μ1 ≠ μ2",
            "Sample Sizes":                f"n1={n1}, n2={n2}",
            "Sample Means":                f"M1={mean1:.2f}, M2={mean2:.2f}",
            "Mean Difference":             f"{mean_diff:.4f}",
            "t-statistic":                 f"{t_stat:.4f}",
            "Degrees of Freedom (df)":     f"{df:.2f}",
            "p-value":                     f"{p_val:.4f}",
            "95% CI of Difference":        f"({ci[0]:.4f}, {ci[1]:.4f})",
            "Decision":                    "Reject H0" if p_val < self.alpha else "Fail to Reject H0",
        }
        self._print_table("Independent Two-Sample t-Test", metrics)
        self._generate_conclusion(p_val, "Independent t-Test", f"between {label1} and {label2}")

        # Plot
        plt.figure(figsize=(8, 5))
        df_plot = pd.DataFrame({
            "Value": np.concatenate([g1, g2]),
            "Group": [label1] * len(g1) + [label2] * len(g2),
        })
        sns.boxplot(x="Group",  y="Value", data=df_plot, palette="Pastel1")
        sns.stripplot(x="Group", y="Value", data=df_plot, color="black", alpha=0.3, jitter=True)
        plt.title("Independent Two-Sample Comparison")
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # 3. Paired t-Test
    # ------------------------------------------------------------------

    def paired_ttest(self, before, after, label_before: str = "Before", label_after: str = "After") -> None:
        """
        Perform a paired t-test on matched before/after observations.

        Parameters
        ----------
        before, after           : array-like — matched observations (must be same length)
        label_before, label_after : str      — labels for plots and output
        """
        before      = np.array(before)
        after       = np.array(after)
        differences = after - before
        n           = len(differences)

        # Normality check on differences
        _, p_norm = stats.shapiro(differences)
        print("\n--- Assumption Check ---")
        print(f"Normality of Differences (Shapiro): p={p_norm:.4f}")

        # Test
        t_stat, p_val = stats.ttest_rel(before, after)
        df        = n - 1
        mean_diff = np.mean(differences)
        ci        = stats.t.interval(1 - self.alpha, df, loc=mean_diff, scale=stats.sem(differences))

        # Report
        metrics = {
            "Null Hypothesis (H0)":       "μ_difference = 0",
            "Alternative Hypothesis (Ha)": "μ_difference ≠ 0",
            "Sample Size (Pairs)":         n,
            "Mean Before":                 f"{np.mean(before):.2f}",
            "Mean After":                  f"{np.mean(after):.2f}",
            "Mean Difference":             f"{mean_diff:.4f}",
            "t-statistic":                 f"{t_stat:.4f}",
            "Degrees of Freedom (df)":     df,
            "p-value":                     f"{p_val:.4f}",
            "95% CI of Difference":        f"({ci[0]:.4f}, {ci[1]:.4f})",
            "Decision":                    "Reject H0" if p_val < self.alpha else "Fail to Reject H0",
        }
        self._print_table("Paired t-Test Results", metrics)
        self._generate_conclusion(
            p_val, "Paired t-Test",
            f"across treatments ({label_before} vs {label_after})"
        )

        # Plot — two-panel figure
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        for i in range(len(before)):
            axes[0].plot([0, 1], [before[i], after[i]], color="gray", alpha=0.4, marker="o")
        axes[0].set_xticks([0, 1])
        axes[0].set_xticklabels([label_before, label_after])
        axes[0].set_title("Individual Subject Trajectories")

        sns.boxplot(y=differences, ax=axes[1], color="salmon")
        axes[1].axhline(0, color="black", linestyle="--")
        axes[1].set_title("Boxplot of Pairwise Differences (After - Before)")
        axes[1].set_ylabel("Difference")

        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Demo / Test-drive
# ---------------------------------------------------------------------------

def run_demo(toolkit: StatsToolkit) -> None:
    """Run all three tests on reproducible synthetic data."""
    np.random.seed(42)

    print("\n" + "=" * 60)
    print("DEMO: ONE-SAMPLE T-TEST")
    print("=" * 60)
    mock_scores = np.random.normal(loc=72, scale=8, size=30)
    toolkit.one_sample_ttest(mock_scores, pop_mean=70, label="Exam Scores")

    print("\n" + "=" * 60)
    print("DEMO: INDEPENDENT TWO-SAMPLE T-TEST")
    print("=" * 60)
    group_A = np.random.normal(loc=55, scale=10, size=25)
    group_B = np.random.normal(loc=62, scale=12, size=25)
    toolkit.independent_ttest(group_A, group_B, "Drug A Group", "Drug B Group")

    print("\n" + "=" * 60)
    print("DEMO: PAIRED T-TEST")
    print("=" * 60)
    weight_before = np.random.normal(loc=80, scale=10, size=20)
    weight_after  = weight_before - np.random.normal(loc=3, scale=2, size=20)
    toolkit.paired_ttest(weight_before, weight_after, "Pre-Diet", "Post-Diet")


# ---------------------------------------------------------------------------
# Interactive user-input mode
# ---------------------------------------------------------------------------

def get_user_list(prompt_text: str) -> list:
    """Prompt the user for comma-separated numbers and return a list of floats."""
    print(f"\n[Input Required]: {prompt_text}")
    raw = input("Enter values separated by commas (e.g., 23.5, 45, 12.2): ")
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def run_interactive(engine: StatsToolkit) -> None:
    """Present a menu and run the chosen test on user-supplied data."""
    print("\nChoose your test type:")
    print("  1 — One-Sample t-Test")
    print("  2 — Independent Two-Sample t-Test")
    print("  3 — Paired t-Test")

    choice = input("Enter choice (1, 2, or 3): ").strip()

    if choice == "1":
        data     = get_user_list("Enter your sample dataset values")
        pop_mean = float(input("Enter the hypothesized population mean (H0 value): "))
        engine.one_sample_ttest(data, pop_mean, label="Custom Data")

    elif choice == "2":
        g1 = get_user_list("Enter values for Group 1")
        g2 = get_user_list("Enter values for Group 2")
        engine.independent_ttest(g1, g2, "Group 1", "Group 2")

    elif choice == "3":
        before = get_user_list("Enter the BEFORE values")
        after  = get_user_list("Enter the AFTER values (must match length of BEFORE)")
        if len(before) != len(after):
            print(f"Error: Arrays must be the same length. (Got {len(before)} vs {len(after)})")
        else:
            engine.paired_ttest(before, after, "Before Treatment", "After Treatment")

    else:
        print("Invalid selection. Please run again and enter 1, 2, or 3.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    engine = StatsToolkit(alpha=0.05)

    answer = input("Run demo with synthetic data? (Y/N): ").strip().upper()
    if answer == "Y":
        run_demo(engine)
    else:
        run_interactive(engine)
