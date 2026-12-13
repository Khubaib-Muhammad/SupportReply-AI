
import os
import re
import json
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

# -----------------------------------------
# 1. Project configuration
# -----------------------------------------

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RAW_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "raw",
    "bitext_customer_support.csv"
)

PROCESSED_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "processed"
)

os.makedirs(PROCESSED_DIR, exist_ok=True)

RANDOM_STATE = 42

# -----------------------------------------
# 2. Load original dataset
# -----------------------------------------

print("=" * 65)
print("SUPPORTREPLY AI - DATASET SPLITTING")
print("=" * 65)

df = pd.read_csv(RAW_PATH)

print("\nOriginal records:", len(df))

# -----------------------------------------
# 3. Create normalized grouping keys
# -----------------------------------------

def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s{}]", "", text)
    return text.strip()


groups = df["instruction"].apply(normalize_text)

print("Unique instruction groups:", groups.nunique())

# -----------------------------------------
# 4. First split: 90% / 10%
# -----------------------------------------

splitter_test = GroupShuffleSplit(
    n_splits=1,
    test_size=0.10,
    random_state=RANDOM_STATE
)

train_val_indices, test_indices = next(
    splitter_test.split(df, groups=groups)
)

train_val_df = df.iloc[train_val_indices].copy()
test_df = df.iloc[test_indices].copy()

train_val_groups = groups.iloc[train_val_indices]

# -----------------------------------------
# 5. Second split: approximately 80% / 10%
# -----------------------------------------

splitter_val = GroupShuffleSplit(
    n_splits=1,
    test_size=1/9,
    random_state=RANDOM_STATE + 1
)

train_relative_indices, val_relative_indices = next(
    splitter_val.split(
        train_val_df,
        groups=train_val_groups
    )
)

train_df = train_val_df.iloc[train_relative_indices].copy()
val_df = train_val_df.iloc[val_relative_indices].copy()

# -----------------------------------------
# 6. Verify split sizes
# -----------------------------------------

print("\nSPLIT SIZES")

print(f"Training:   {len(train_df):,} ({len(train_df)/len(df)*100:.2f}%)")
print(f"Validation: {len(val_df):,} ({len(val_df)/len(df)*100:.2f}%)")
print(f"Testing:    {len(test_df):,} ({len(test_df)/len(df)*100:.2f}%)")

# -----------------------------------------
# 7. Check for instruction leakage
# -----------------------------------------

train_groups = set(groups.iloc[train_df.index])
val_groups = set(groups.iloc[val_df.index])
test_groups = set(groups.iloc[test_df.index])

train_val_overlap = train_groups.intersection(val_groups)
train_test_overlap = train_groups.intersection(test_groups)
val_test_overlap = val_groups.intersection(test_groups)

print("\nINSTRUCTION LEAKAGE CHECK")

print("Train / Validation overlap:", len(train_val_overlap))
print("Train / Test overlap:", len(train_test_overlap))
print("Validation / Test overlap:", len(val_test_overlap))

assert len(train_val_overlap) == 0
assert len(train_test_overlap) == 0
assert len(val_test_overlap) == 0

# -----------------------------------------
# 8. Check category distribution
# -----------------------------------------

print("\nCATEGORY DISTRIBUTION")

for name, split_df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:
    print(f"\n{name}")
    print(split_df["category"].value_counts())

# -----------------------------------------
# 9. Save datasets
# -----------------------------------------

train_df.to_csv(
    os.path.join(PROCESSED_DIR, "train.csv"),
    index=False
)

val_df.to_csv(
    os.path.join(PROCESSED_DIR, "validation.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(PROCESSED_DIR, "test.csv"),
    index=False
)

# -----------------------------------------
# 10. Save reproducibility metadata
# -----------------------------------------

metadata = {
    "dataset": "Bitext Customer Support",
    "random_state": RANDOM_STATE,
    "split_method": "GroupShuffleSplit",
    "grouping_column": "normalized instruction",
    "original_records": len(df),
    "train_records": len(train_df),
    "validation_records": len(val_df),
    "test_records": len(test_df),
    "leakage_check": "passed"
}

metadata_path = os.path.join(
    PROCESSED_DIR,
    "split_metadata.json"
)

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("\nSAVED FILES")
print("data/processed/train.csv")
print("data/processed/validation.csv")
print("data/processed/test.csv")
print("data/processed/split_metadata.json")

print("\nAll leakage checks passed!")
print("DATASET SPLITTING COMPLETED!")
