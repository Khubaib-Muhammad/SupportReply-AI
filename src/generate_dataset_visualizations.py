
from pathlib import Path
from collections import Counter
import re

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/raw/bitext_customer_support.csv"
OUTPUT_DIR = ROOT / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("DATASET VISUALIZATION GENERATOR")
print("=" * 60)

print(f"Dataset records: {len(df):,}")
print(f"Dataset columns: {len(df.columns)}")


# ============================================================
# 3. VISUALIZATION STYLE
# ============================================================

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300
})

BLUE = "#245A81"
LIGHT_BLUE = "#6BAED6"
NAVY = "#153A5B"


def save_figure(fig, filename):
    path = OUTPUT_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Generated: {filename}")


# ============================================================
# 4. CATEGORY DISTRIBUTION
# ============================================================

category_counts = df["category"].value_counts().sort_values()

fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.barh(
    category_counts.index,
    category_counts.values,
    color=BLUE,
    edgecolor=NAVY
)

ax.bar_label(bars, fmt="%d", padding=5)

ax.set_title(
    "Distribution of Customer Support Categories",
    pad=18
)

ax.set_xlabel("Number of Records")
ax.set_ylabel("Category")
ax.set_xlim(0, category_counts.max() * 1.15)

ax.grid(axis="y", visible=False)

sns.despine()

save_figure(fig, "09_category_distribution.png")


# ============================================================
# 5. INTENT DISTRIBUTION
# ============================================================

intent_counts = df["intent"].value_counts().sort_values()

fig, ax = plt.subplots(figsize=(12, 12))

bars = ax.barh(
    intent_counts.index,
    intent_counts.values,
    color=BLUE,
    edgecolor=NAVY
)

ax.bar_label(bars, fmt="%d", padding=5)

ax.set_title(
    "Distribution of Customer Support Intents",
    pad=18
)

ax.set_xlabel("Number of Records")
ax.set_ylabel("Intent")
ax.set_xlim(0, intent_counts.max() * 1.15)

ax.grid(axis="y", visible=False)

sns.despine()

save_figure(fig, "10_intent_distribution.png")


# ============================================================
# 6. RESPONSE LENGTH DISTRIBUTION
# ============================================================

def tokenize_text(text):
    return re.findall(
        r"\w+(?:['’]\w+)*|[^\w\s]",
        str(text).lower(),
        flags=re.UNICODE
    )


response_lengths = (
    df["response"]
    .dropna()
    .apply(lambda text: len(tokenize_text(text)))
)

mean_length = response_lengths.mean()
median_length = response_lengths.median()

fig, ax = plt.subplots(figsize=(11, 6))

ax.hist(
    response_lengths,
    bins=40,
    color=LIGHT_BLUE,
    edgecolor=NAVY,
    alpha=0.9
)

ax.axvline(
    mean_length,
    color="#C0392B",
    linestyle="--",
    linewidth=2,
    label=f"Mean: {mean_length:.2f} tokens"
)

ax.axvline(
    median_length,
    color="#218838",
    linestyle="-.",
    linewidth=2,
    label=f"Median: {median_length:.0f} tokens"
)

ax.set_title(
    "Distribution of Customer Support Response Lengths",
    pad=18
)

ax.set_xlabel("Response Length (Tokens)")
ax.set_ylabel("Frequency")
ax.legend()

sns.despine()

save_figure(fig, "11_response_length_distribution.png")


# ============================================================
# 7. TOP 20 MOST FREQUENT WORDS
# ============================================================

# Use only training responses for vocabulary analysis.

train_path = ROOT / "data/processed/train.csv"

train_df = pd.read_csv(train_path)

word_counts = Counter()

for response in train_df["response"].dropna():

    tokens = tokenize_text(response)

    alphabetic_words = [
        token for token in tokens
        if token.isalpha()
    ]

    word_counts.update(alphabetic_words)


top_words = pd.Series(
    dict(word_counts.most_common(20))
).sort_values()

fig, ax = plt.subplots(figsize=(11, 8))

bars = ax.barh(
    top_words.index,
    top_words.values,
    color=BLUE,
    edgecolor=NAVY
)

ax.bar_label(
    bars,
    labels=[f"{int(value):,}" for value in top_words.values],
    padding=5
)

ax.set_title(
    "Top 20 Most Frequent Words in Training Responses",
    pad=18
)

ax.set_xlabel("Word Frequency")
ax.set_ylabel("Word")
ax.set_xlim(0, top_words.max() * 1.18)

ax.grid(axis="y", visible=False)

sns.despine()

save_figure(fig, "12_top20_frequent_words.png")


# ============================================================
# 8. DATASET OVERVIEW AND MISSING-VALUE ANALYSIS
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6),
    gridspec_kw={"width_ratios": [1, 1.2]}
)

fig.suptitle(
    "Dataset Overview and Missing-Value Analysis",
    fontsize=18,
    fontweight="bold"
)


# Dataset overview table

overview = [
    ["Total records", f"{len(df):,}"],
    ["Total columns", str(len(df.columns))],
    ["Unique categories", str(df["category"].nunique())],
    ["Unique intents", str(df["intent"].nunique())],
    ["Missing values", f"{df.isna().sum().sum():,}"],
    ["Exact duplicate rows", f"{df.duplicated().sum():,}"]
]

axes[0].axis("off")

axes[0].set_title(
    "Dataset Summary",
    fontsize=14,
    pad=15
)

table = axes[0].table(
    cellText=overview,
    colLabels=["Attribute", "Value"],
    cellLoc="center",
    colLoc="center",
    loc="center",
    colWidths=[0.65, 0.35]
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.2)

for (row, col), cell in table.get_celld().items():

    cell.set_edgecolor("#D0D7DE")

    if row == 0:
        cell.set_facecolor(NAVY)
        cell.set_text_props(
            color="white",
            weight="bold"
        )
    else:
        cell.set_facecolor(
            "#EDF4FA" if row % 2 else "white"
        )


# Missing-value chart

missing_percent = df.isna().mean() * 100
complete_percent = 100 - missing_percent

axes[1].barh(
    df.columns,
    complete_percent,
    color=BLUE,
    label="Non-missing values"
)

axes[1].barh(
    df.columns,
    missing_percent,
    left=complete_percent,
    color="#C0392B",
    label="Missing values"
)

for index, value in enumerate(complete_percent):

    if value > 10:
        axes[1].text(
            value / 2,
            index,
            f"{value:.1f}% complete",
            ha="center",
            va="center",
            color="white",
            fontweight="bold"
        )

axes[1].set_title(
    "Data Completeness by Column",
    fontsize=14,
    pad=15
)

axes[1].set_xlabel("Percentage of Records (%)")
axes[1].set_xlim(0, 100)
axes[1].invert_yaxis()

axes[1].legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=2
)

axes[1].grid(axis="y", visible=False)

sns.despine(ax=axes[1])

save_figure(fig, "13_dataset_overview.png")


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("DATASET VISUALIZATIONS GENERATED SUCCESSFULLY")
print("=" * 60)

print(f"Total records:       {len(df):,}")
print(f"Unique categories:   {df['category'].nunique()}")
print(f"Unique intents:      {df['intent'].nunique()}")
print(f"Missing values:      {df.isna().sum().sum():,}")
print(f"Duplicate records:   {df.duplicated().sum():,}")

print(f"\nMean response length:   {mean_length:.2f}")
print(f"Median response length: {median_length:.2f}")
print(f"Maximum response length: {response_lengths.max()}")

print("\nTop 20 frequent training words:")

for rank, (word, count) in enumerate(
    word_counts.most_common(20),
    start=1
):
    print(f"{rank:2}. {word:<15} {count:>10,}")

print(f"\nOutput directory: {OUTPUT_DIR}")
print("Total new figures: 5")

