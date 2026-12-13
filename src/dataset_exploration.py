
import os
import pandas as pd
from datasets import load_dataset

# -----------------------------------
# 1. Project configuration
# -----------------------------------

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

print("=" * 65)
print("SUPPORTREPLY AI - DATASET EXPLORATION")
print("=" * 65)

# -----------------------------------
# 2. Download and load dataset
# -----------------------------------

print("\nDownloading dataset...")

dataset = load_dataset(DATASET_ID)

print("\nAvailable splits:")
for split_name, split_data in dataset.items():
    print(f"{split_name}: {len(split_data):,} records")

# -----------------------------------
# 3. Convert to Pandas
# -----------------------------------

df = dataset["train"].to_pandas()

print("\nDataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

# -----------------------------------
# 4. Missing values
# -----------------------------------

print("\nMissing values:")
print(df.isnull().sum())

# -----------------------------------
# 5. Duplicate records
# -----------------------------------

print("\nDuplicate records:", df.duplicated().sum())

# -----------------------------------
# 6. Category and intent analysis
# -----------------------------------

print("\nUnique categories:", df["category"].nunique())
print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nUnique intents:", df["intent"].nunique())
print("\nIntent distribution:")
print(df["intent"].value_counts())

# -----------------------------------
# 7. Text length analysis
# -----------------------------------

df["instruction_words"] = df["instruction"].fillna("").str.split().str.len()
df["response_words"] = df["response"].fillna("").str.split().str.len()

print("\nInstruction word statistics:")
print(df["instruction_words"].describe())

print("\nResponse word statistics:")
print(df["response_words"].describe())

# -----------------------------------
# 8. Total word count
# -----------------------------------

instruction_words = df["instruction"].fillna("").str.split().str.len().sum()
response_words = df["response"].fillna("").str.split().str.len().sum()

print("\nTotal instruction words:", f"{instruction_words:,}")
print("Total response words:", f"{response_words:,}")
print("Combined word count:", f"{instruction_words + response_words:,}")

# -----------------------------------
# 9. Display sample records
# -----------------------------------

print("\nSAMPLE CUSTOMER SUPPORT RECORDS")
print("=" * 65)

for index, row in df.head(5).iterrows():
    print(f"\nRecord {index + 1}")
    print("Category:", row["category"])
    print("Intent:", row["intent"])
    print("Customer:", row["instruction"])
    print("Support:", row["response"])

# -----------------------------------
# 10. Save original dataset locally
# -----------------------------------

output_path = os.path.join(
    RAW_DIR,
    "bitext_customer_support.csv"
)

df.drop(
    columns=["instruction_words", "response_words"]
).to_csv(output_path, index=False)

print("\nOriginal dataset saved to:")
print(output_path)

print("\nDATASET EXPLORATION COMPLETED!")
