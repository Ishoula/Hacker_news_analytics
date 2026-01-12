"""Exploratory data analysis for the Hacker News front-page dataset."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt     
import pandas as pd
import seaborn as sns
from scipy import stats


QUESTIONS: list[str] = [
    "What is the distribution of story ranks, votes, and comment counts?",
    "How strongly are votes and comments associated with one another?",
    "Which stories deviate most from the expected rank-vote relationship?",
    "Are there potential data-quality issues (missing data, duplicated rows, zeros)?",
    "Does the top-ranked cohort behave differently from the remaining stories?",
]


def _write_text(lines: Iterable[str], path: Path) -> None:
    text = "\n".join(lines)
    path.write_text(text, encoding="utf-8")


def _capture_dataframe_info(df: pd.DataFrame) -> str:
    buffer = io.StringIO()
    df.info(buf=buffer, show_counts=True)
    return buffer.getvalue()


def analyze_structure(df: pd.DataFrame, output_dir: Path) -> None:
    numeric_cols = ["Rank", "Votes", "Comments"]
    structure_lines = [f"Dataset shape: {df.shape}"]
    structure_lines.append("")
    structure_lines.append("Column dtypes and non-null counts:")
    structure_lines.append(_capture_dataframe_info(df))

    descriptive = df[numeric_cols].describe().round(2)
    descriptive.to_csv(output_dir / "numeric_summary.csv")

    correlation = df[numeric_cols].corr(method="spearman").round(3)
    correlation.to_csv(output_dir / "spearman_correlation.csv")

    top_by_votes = df.nlargest(5, "Votes")[
        ["Rank", "Title", "Votes", "Comments"]
    ]
    top_by_votes.to_csv(output_dir / "top5_by_votes.csv", index=False)

    structure_lines.append("Numeric summary saved to numeric_summary.csv")
    structure_lines.append("Spearman correlation saved to spearman_correlation.csv")
    structure_lines.append("Top 5 stories by votes saved to top5_by_votes.csv")

    _write_text(structure_lines, output_dir / "structure_overview.txt")


def generate_visualizations(df: pd.DataFrame, figures_dir: Path) -> None:
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.histplot(df["Votes"], bins=10, kde=True, color="#1f77b4")
    plt.title("Distribution of Votes")
    plt.xlabel("Votes")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(figures_dir / "votes_distribution.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(df["Comments"], bins=10, kde=True, color="#ff7f0e")
    plt.title("Distribution of Comments")
    plt.xlabel("Comments")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(figures_dir / "comments_distribution.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.regplot(
        data=df,
        x="Votes",
        y="Comments",
        scatter_kws={"s": 60, "alpha": 0.8},
        line_kws={"color": "#d62728"},
    )
    plt.title("Votes vs. Comments")
    plt.xlabel("Votes")
    plt.ylabel("Comments")
    plt.tight_layout()
    plt.savefig(figures_dir / "votes_vs_comments.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="Rank", y="Votes", palette="viridis")
    plt.title("Votes by Rank")
    plt.xlabel("Rank")
    plt.ylabel("Votes")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(figures_dir / "votes_by_rank.png", dpi=200)
    plt.close()


def run_hypothesis_tests(df: pd.DataFrame, output_dir: Path) -> None:
    results = []

    # Hypothesis 1: Votes and Comments are positively associated.
    spearman_rho, spearman_p = stats.spearmanr(df["Votes"], df["Comments"])
    results.append(
        {
            "hypothesis": "Votes and comments have a positive monotonic relationship",
            "statistic": round(spearman_rho, 3),
            "p_value": round(spearman_p, 4),
            "test": "Spearman correlation",
        }
    )

    # Hypothesis 2: Top 10 ranks have higher votes than the rest.
    top_10 = df.nsmallest(10, "Rank")["Votes"]
    remaining = df[~df.index.isin(top_10.index)]["Votes"]
    if not remaining.empty:
        mannwhitney = stats.mannwhitneyu(top_10, remaining, alternative="greater")
        results.append(
            {
                "hypothesis": "Top-10 ranked stories attract more votes than lower-ranked stories",
                "statistic": round(mannwhitney.statistic, 3),
                "p_value": round(mannwhitney.pvalue, 4),
                "test": "Mann-Whitney U (one-sided)",
            }
        )

    pd.DataFrame(results).to_csv(output_dir / "hypothesis_tests.csv", index=False)


def detect_data_issues(df: pd.DataFrame, output_dir: Path) -> None:
    issues_lines = ["Data-quality checks:"]
    issues_lines.append(f"Missing values per column:\n{df.isna().sum().to_string()}")
    issues_lines.append(f"Duplicated rows: {df.duplicated().sum()}")
    zero_votes = (df["Votes"] == 0).sum()
    zero_comments = (df["Comments"] == 0).sum()
    issues_lines.append(f"Stories with zero votes: {zero_votes}")
    issues_lines.append(f"Stories with zero comments: {zero_comments}")

    high_rank_low_votes = df[df["Rank"] <= 10]["Votes"].lt(df["Votes"].median()).sum()
    issues_lines.append(
        "Top-10 stories below median votes: " f"{high_rank_low_votes}"
    )

    _write_text(issues_lines, output_dir / "data_quality_checks.txt")


def build_summary(df: pd.DataFrame, output_dir: Path) -> None:
    numeric_cols = ["Rank", "Votes", "Comments"]
    correlation = df[numeric_cols].corr(method="spearman").round(3)
    top_vote = df.loc[df["Votes"].idxmax()]
    top_comments = df.loc[df["Comments"].idxmax()]

    report_lines = ["# Hacker News Front Page – EDA Summary", ""]
    report_lines.append("## Guiding Questions")
    for question in QUESTIONS:
        report_lines.append(f"- {question}")

    report_lines.append("")
    report_lines.append("## Key Insights")
    report_lines.append(
        f"- Votes range from {df['Votes'].min()} to {df['Votes'].max()} (median: {df['Votes'].median()})."
    )
    report_lines.append(
        f"- Comments range from {df['Comments'].min()} to {df['Comments'].max()} (median: {df['Comments'].median()})."
    )
    report_lines.append(
        f"- Spearman correlation between votes and comments: {correlation.loc['Votes', 'Comments']}"
    )
    report_lines.append(
        f"- Highest-voted story: '{top_vote['Title']}' with {top_vote['Votes']} votes and {top_vote['Comments']} comments."
    )
    report_lines.append(
        f"- Most-discussed story: '{top_comments['Title']}' with {top_comments['Comments']} comments and {top_comments['Votes']} votes."
    )

    report_lines.append("")
    report_lines.append("## Potential Issues")
    report_lines.append(
        f"- {df.duplicated().sum()} duplicated rows detected; {df.isna().sum().sum()} missing values."
    )
    report_lines.append(
        f"- {int((df['Votes'] == 0).sum())} stories with zero votes and {int((df['Comments'] == 0).sum())} stories with zero comments."
    )

    report_lines.append("")
    report_lines.append("## Next Steps")
    report_lines.append(
        "- Investigate stories with zero engagement for potential scraping issues or edge cases."
    )
    report_lines.append(
        "- Compare engagement metrics over time by collecting additional snapshots."
    )
    report_lines.append(
        "- Enrich the dataset with metadata (e.g., domain categories) to explain outliers."
    )

    _write_text(report_lines, output_dir / "eda_summary.md")


def main() -> None:
    data_path = Path("hackernews.csv")
    if not data_path.exists():
        raise FileNotFoundError(f"Could not find dataset at {data_path!s}")

    output_dir = Path("eda_outputs")
    figures_dir = output_dir / "figures"
    output_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Guiding questions for analysis:")
    for question in QUESTIONS:
        print(f"- {question}")

    df = pd.read_csv(data_path)
    print(f"\nLoaded dataset with shape {df.shape} and columns {list(df.columns)}")

    analyze_structure(df, output_dir)
    generate_visualizations(df, figures_dir)
    run_hypothesis_tests(df, output_dir)
    detect_data_issues(df, output_dir)
    build_summary(df, output_dir)

    print("\nEDA artifacts generated in:", output_dir.resolve())


if __name__ == "__main__":
    main()
