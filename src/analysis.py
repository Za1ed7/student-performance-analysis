"""Reproducible exploratory analysis of student performance scores."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

SCORE_COLUMNS = ["math score", "reading score", "writing score"]
EXPECTED_COLUMNS = {
    "gender", "race/ethnicity", "parental level of education", "lunch",
    "test preparation course", *SCORE_COLUMNS,
}
CATEGORICAL_COLUMNS = [
    "gender", "race/ethnicity", "parental level of education", "lunch",
    "test preparation course",
]


def project_root() -> Path:
    """Return the repository root based on this file's location."""
    return Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv-path", type=Path,
        help="CSV dataset path (default: data/StudentsPerformance.csv)",
    )
    return parser.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put an authorized CSV at "
            "data/StudentsPerformance.csv or pass --csv-path."
        )
    frame = pd.read_csv(path)
    missing = EXPECTED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].astype("category")
    for column in SCORE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def print_summary(frame: pd.DataFrame) -> None:
    print(f"Dimensions: {frame.shape[0]} rows x {frame.shape[1]} columns")
    print("\nColumn data types:\n", frame.dtypes.to_string())
    print("\nMissing values by column:\n", frame.isna().sum().to_string())
    print(f"\nDuplicate rows: {frame.duplicated().sum()}")
    print("\nScore descriptive statistics:\n", frame[SCORE_COLUMNS].describe().to_string())
    print("\nPearson correlation matrix:\n", frame[SCORE_COLUMNS].corr(method="pearson").to_string())
    qualifying = frame.loc[frame["math score"] >= 70]
    print(f"\nStudents with math score >= 70: {len(qualifying)}")
    print(f"Maximum math score: {frame['math score'].max()}")
    print("\nTop five students by math score:\n", frame.sort_values("math score", ascending=False).head(5).to_string(index=False))


def save_figures(frame: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=frame, x="math score", bins=20, kde=True, ax=ax)
    ax.set(title="Math Score Distribution", xlabel="Math score", ylabel="Number of students")
    fig.tight_layout()
    fig.savefig(output_dir / "math_score_histogram.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=frame, y="math score", ax=ax)
    ax.set(title="Math Score Box Plot", ylabel="Math score")
    fig.tight_layout()
    fig.savefig(output_dir / "math_score_boxplot.png", dpi=150)
    plt.close(fig)

    grid = sns.pairplot(frame[SCORE_COLUMNS])
    grid.figure.suptitle("Pairwise Score Distributions", y=1.02)
    grid.figure.savefig(output_dir / "score_pairplot.png", dpi=150, bbox_inches="tight")
    plt.close(grid.figure)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.kdeplot(data=frame, x="math score", fill=True, ax=ax)
    ax.set(title="Math Score Density", xlabel="Math score", ylabel="Density")
    fig.tight_layout()
    fig.savefig(output_dir / "math_score_kde.png", dpi=150)
    plt.close(fig)

    for column, filename, title, xlabel in [
        ("gender", "count_by_gender.png", "Students by Gender", "Gender"),
        ("race/ethnicity", "count_by_race_ethnicity.png", "Students by Race/Ethnicity", "Race/ethnicity group"),
        ("lunch", "count_by_lunch.png", "Students by Lunch Type", "Lunch type"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.countplot(data=frame, x=column, ax=ax)
        ax.set(title=title, xlabel=xlabel, ylabel="Number of students")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=frame, x="math score", y="reading score", s=28, alpha=0.55, ax=ax)
    ax.set(title="Math and Reading Scores", xlabel="Math score", ylabel="Reading score")
    fig.tight_layout()
    fig.savefig(output_dir / "math_vs_reading_scatter.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(frame[SCORE_COLUMNS].corr(method="pearson"), annot=True, cmap="coolwarm", fmt=".4f", vmin=-1, vmax=1, cbar_kws={"label": "Pearson correlation"}, ax=ax)
    ax.set_title("Score Correlation Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "score_correlation_heatmap.png", dpi=150)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    root = project_root()
    csv_path = args.csv_path.expanduser().resolve() if args.csv_path else root / "data" / "StudentsPerformance.csv"
    try:
        frame = load_dataset(csv_path)
        print_summary(frame)
        save_figures(frame, root / "outputs" / "figures")
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
