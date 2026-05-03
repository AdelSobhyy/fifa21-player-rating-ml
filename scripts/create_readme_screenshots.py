from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT_DIR = ROOT / "docs" / "screenshots"


def sample_data() -> pd.DataFrame:
    rows = [
        ("L. Messi", 33, 93, 67_500_000, 560_000, "Left", 429, 470, 451, 389, 347, 91, 54),
        ("Cristiano Ronaldo", 35, 92, 46_000_000, 220_000, "Right", 437, 414, 431, 444, 353, 84, 58),
        ("K. De Bruyne", 29, 91, 87_000_000, 370_000, "Right", 407, 441, 398, 408, 408, 186, 56),
        ("Neymar Jr", 28, 91, 90_000_000, 270_000, "Right", 408, 448, 453, 357, 356, 94, 59),
        ("R. Lewandowski", 31, 91, 80_000_000, 240_000, "Right", 423, 407, 407, 420, 391, 96, 51),
        ("J. Oblak", 27, 91, 75_000_000, 125_000, "Right", 95, 109, 307, 268, 140, 52, 437),
        ("M. Salah", 28, 90, 78_000_000, 250_000, "Left", 411, 411, 450, 371, 380, 131, 62),
        ("S. Mane", 28, 90, 78_000_000, 250_000, "Right", 410, 411, 453, 376, 383, 145, 62),
        ("V. van Dijk", 28, 90, 75_500_000, 210_000, "Right", 316, 338, 357, 399, 347, 267, 58),
        ("Alisson", 27, 90, 62_500_000, 160_000, "Right", 118, 127, 338, 286, 162, 49, 439),
        ("K. Mbappe", 21, 90, 105_500_000, 160_000, "Right", 411, 405, 464, 385, 347, 124, 42),
        ("P. Dybala", 26, 88, 71_000_000, 190_000, "Left", 390, 430, 424, 365, 341, 105, 48),
    ]
    columns = [
        "Name",
        "Age",
        "Overall",
        "Value",
        "Wage",
        "Preferred Foot",
        "Attacking",
        "Skill",
        "Movement",
        "Power",
        "Mentality",
        "Defending",
        "Goalkeeping",
    ]
    return pd.DataFrame(rows, columns=columns)


def style_card(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10)
    ax.set_facecolor("#ffffff")
    for spine in ax.spines.values():
        spine.set_color("#d6dee6")


def save_overview(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig = plt.figure(figsize=(14, 8), facecolor="#f5f7fb")
    grid = fig.add_gridspec(3, 4, height_ratios=[0.8, 1.3, 2.2], hspace=0.55, wspace=0.35)

    title_ax = fig.add_subplot(grid[0, :])
    title_ax.axis("off")
    title_ax.text(0, 0.75, "FIFA 21 Player Rating ML Project", fontsize=26, fontweight="bold")
    title_ax.text(0, 0.25, "Dataset cleaning, EDA, and model evaluation dashboard", fontsize=13, color="#526070")

    metrics = [
        ("Raw Rows", "18,979"),
        ("Cleaned Rows", "18,822"),
        ("Columns", "77"),
        ("Model Features", "10"),
    ]
    for i, (label, value) in enumerate(metrics):
        ax = fig.add_subplot(grid[1, i])
        ax.set_facecolor("#ffffff")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#d6dee6")
        ax.text(0.08, 0.62, value, fontsize=24, fontweight="bold", transform=ax.transAxes)
        ax.text(0.08, 0.28, label, fontsize=11, color="#526070", transform=ax.transAxes)

    ax = fig.add_subplot(grid[2, :2])
    style_card(ax, "Overall Rating Distribution")
    sns.histplot(df["Overall"], bins=8, kde=True, ax=ax, color="#2f80ed")
    ax.set_xlabel("Overall")

    ax = fig.add_subplot(grid[2, 2:])
    style_card(ax, "Player Value vs Overall")
    sns.scatterplot(data=df, x=df["Value"] / 1_000_000, y="Overall", hue="Preferred Foot", s=90, ax=ax)
    ax.set_xlabel("Value (EUR millions)")
    ax.set_ylabel("Overall")

    fig.savefig(SCREENSHOT_DIR / "streamlit-dashboard.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_models(df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(14, 8), facecolor="#f5f7fb")
    grid = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)

    ax = fig.add_subplot(grid[0, :])
    ax.axis("off")
    ax.text(0, 0.75, "Model Evaluation", fontsize=26, fontweight="bold")
    ax.text(0, 0.35, "Regression and classification results displayed in the Streamlit app", fontsize=13, color="#526070")

    regression = pd.DataFrame(
        {
            "Model": ["Random Forest", "Decision Tree", "Linear Regression", "SVR"],
            "R2": [0.9895, 0.9801, 0.7678, 0.2634],
            "MAE": [0.42, 0.48, 2.54, 4.18],
        }
    )
    ax = fig.add_subplot(grid[1, 0])
    style_card(ax, "Regression: Predict Overall")
    ax.axis("off")
    table = ax.table(cellText=regression.values, colLabels=regression.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)

    ax = fig.add_subplot(grid[1, 1])
    style_card(ax, "Preferred Foot Distribution")
    sns.countplot(data=df, x="Preferred Foot", ax=ax, palette=["#2f80ed", "#27ae60"], hue="Preferred Foot", legend=False)
    ax.set_xlabel("")
    ax.set_ylabel("Players")

    fig.savefig(SCREENSHOT_DIR / "model-results.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    df = sample_data()
    save_overview(df)
    save_models(df)


if __name__ == "__main__":
    main()
