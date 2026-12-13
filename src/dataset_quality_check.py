
import os
import re
import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize

# -----------------------------------
# 1. Load dataset
# -----------------------------------

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "raw",
    "bitext_customer_support.csv"
)

df = pd.read_csv(DATA_PATH)

print("=" * 65)
print("SUPPORTREPLY AI - DATA QUALITY ANALYSIS")
print("=" * 65)

# -----------------------------------
# 2. Sentence count
# -----------------------------------

print("\nDownloading sentence tokenizer...")
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

instruction_sentences = sum(
    len(sent_tokenize(str(text)))
    for text in df["instruction"]
)

response_sentences = sum(
    len(sent_tokenize(str(text)))
    for text in df["response"]
)

total_sentences = instruction_sentences + response_sentences

print("\nSENTENCE COUNTS")
print("Instruction sentences:", f"{instruction_sentences:,}")
print("Response sentences:", f"{response_sentences:,}")
print("Combined sentences:", f"{total_sentences:,}")

# -----------------------------------
# 3. Placeholder analysis
# -----------------------------------

placeholder_pattern = r"\{\{.*?\}\}"

instruction_placeholders = (
    df["instruction"]
    .str.findall(placeholder_pattern)
    .explode()
    .dropna()
)

response_placeholders = (
    df["response"]
    .str.findall(placeholder_pattern)
    .explode()
    .dropna()
)

print("\nPLACEHOLDER ANALYSIS")
print("Instruction placeholders:", len(instruction_placeholders))
print("Response placeholders:", len(response_placeholders))

all_placeholders = pd.concat([
    instruction_placeholders,
    response_placeholders
])

print("\nMost common placeholders:")
print(all_placeholders.value_counts().head(15))

# -----------------------------------
# 4. Normalized duplicate analysis
# -----------------------------------

def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s{}]", "", text)
    return text.strip()


normalized_instructions = df["instruction"].apply(normalize_text)
normalized_responses = df["response"].apply(normalize_text)

repeated_instructions = (
    len(normalized_instructions)
    - normalized_instructions.nunique()
)

repeated_responses = (
    len(normalized_responses)
    - normalized_responses.nunique()
)

unique_response_percentage = (
    normalized_responses.nunique() / len(df)
) * 100

print("\nNORMALIZED DUPLICATES")
print("Repeated instructions:", repeated_instructions)
print("Repeated responses:", repeated_responses)

print(
    "Unique response percentage:",
    round(unique_response_percentage, 2),
    "%"
)

# -----------------------------------
# 5. Response length distribution
# -----------------------------------

response_lengths = df["response"].str.split().str.len()

print("\nRESPONSE LENGTH DISTRIBUTION")
print(
    response_lengths.describe(
        percentiles=[0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    )
)

# -----------------------------------
# 6. Flags distribution
# -----------------------------------

print("\nFLAGS DISTRIBUTION")
print(df["flags"].value_counts().head(20))

# -----------------------------------
# 7. Assignment threshold
# -----------------------------------

print("\nASSIGNMENT DATASET SIZE CHECK")
print("Required sentences: 20,000")
print("Available sentences:", f"{total_sentences:,}")
print("Threshold met:", total_sentences >= 20000)

print("\nQUALITY CHECK COMPLETED!")
