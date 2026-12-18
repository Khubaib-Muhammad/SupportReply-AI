import sys
import ast
import json
import time
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model_loader import ModelLoader
from src.predictor import BERTPredictor


BASELINE_COMMIT = "86741ee"


def load_baseline_predictor():

    source = subprocess.check_output(
        [
            "git",
            "show",
            f"{BASELINE_COMMIT}:src/predictor.py"
        ],
        cwd=ROOT
    ).decode("utf-8-sig")

    tree = ast.parse(source)

    for node in tree.body:

        if (
            isinstance(node, ast.ClassDef)
            and node.name == "BERTPredictor"
        ):

            namespace = {
                "torch": torch,
                "F": F,
                "time": time
            }

            exec(
                ast.get_source_segment(source, node),
                namespace
            )

            return namespace["BERTPredictor"]

    raise RuntimeError("Baseline BERT predictor not found.")


print("=" * 65)
print("SUPPORTREPLY AI - BERT RELIABILITY TEST")
print("=" * 65)

loader = ModelLoader()

# Only load BERT for this experiment.
loader.load_bert()

BaselinePredictor = load_baseline_predictor()

baseline = BaselinePredictor(loader)
optimized = BERTPredictor(loader)


short_samples = [
    "i need help with my order",
    "i would like to request a",
    "how can i cancel my",
    "can you tell me the status of",
    "i have a problem with my",
    "where is my",
    "please help me with",
    "i want to return",
    "can i get a refund",
    "i can't access my account"
]

long_samples = [
    ("i need assistance with my account " * 30)
    + "i want to reset my",

    ("please provide information about my order " * 50)
    + "i would like to request a",

    ("customer support service information " * 100)
    + "how can i cancel my",

    ("help " * 500)
    + "i need assistance with my",

    ("order " * 1000)
    + "can you tell me the status of"
]


short_results = []
long_results = []


# ============================================================
# SHORT INPUT EQUIVALENCE
# ============================================================

print("\nSHORT INPUT EQUIVALENCE")
print("-" * 65)

for text in short_samples:

    # Both predictors share the same tokenizer.
    # Explicitly restore each configuration before inference.
    baseline.tokenizer.truncation_side = "right"

    original = baseline.predict(
        text,
        top_k=5
    )

    optimized.tokenizer.truncation_side = "left"

    updated = optimized.predict(
        text,
        top_k=5
    )

    passed = (
        original["predictions"]
        == updated["predictions"]
    )

    short_results.append({
        "text": text,
        "passed": passed
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | {text}"
    )


# ============================================================
# LONG INPUT RELIABILITY
# ============================================================

print("\nLONG INPUT RELIABILITY")
print("-" * 65)

for index, text in enumerate(long_samples, start=1):

    original_success = False
    optimized_success = False

    original_error = None
    optimized_error = None

    try:

        baseline.tokenizer.truncation_side = "right"

        original = baseline.predict(
            text,
            top_k=5
        )

        original_success = (
            len(original["predictions"]) > 0
        )

    except Exception as error:

        original_error = str(error)

    try:

        optimized.tokenizer.truncation_side = "left"

        updated = optimized.predict(
            text,
            top_k=5
        )

        optimized_success = (
            len(updated["predictions"]) > 0
        )

    except Exception as error:

        optimized_error = str(error)

    long_results.append({
        "test": index,
        "input_characters": len(text),
        "original_success": original_success,
        "optimized_success": optimized_success,
        "original_error": original_error,
        "optimized_error": optimized_error
    })

    print(f"\nTest {index}")
    print(f"Input length: {len(text)} characters")
    print(f"Original success: {original_success}")
    print(f"Optimized success: {optimized_success}")

    if original_error:
        print(f"Original error: {original_error}")

    if optimized_error:
        print(f"Optimized error: {optimized_error}")


# ============================================================
# SUMMARY
# ============================================================

short_passed = sum(
    result["passed"]
    for result in short_results
)

original_long_passed = sum(
    result["original_success"]
    for result in long_results
)

optimized_long_passed = sum(
    result["optimized_success"]
    for result in long_results
)

print("\n" + "=" * 65)
print("BERT RELIABILITY SUMMARY")
print("=" * 65)

print(
    f"Short input equivalence: "
    f"{short_passed}/{len(short_samples)}"
)

print(
    f"Original long input success: "
    f"{original_long_passed}/{len(long_samples)}"
)

print(
    f"Optimized long input success: "
    f"{optimized_long_passed}/{len(long_samples)}"
)

passed = (
    short_passed == len(short_samples)
    and optimized_long_passed == len(long_samples)
)

results = {
    "project": "SupportReply-AI",
    "baseline_commit": BASELINE_COMMIT,
    "optimization": "bert_mask_preservation",
    "short_input_tests": len(short_samples),
    "short_input_passed": short_passed,
    "short_input_equivalence_percent": (
        short_passed / len(short_samples)
    ) * 100,
    "long_input_tests": len(long_samples),
    "original_long_input_passed": original_long_passed,
    "optimized_long_input_passed": optimized_long_passed,
    "short_results": short_results,
    "long_results": long_results,
    "verification_passed": passed
}

output = (
    ROOT
    / "results"
    / "deployment"
    / "bert_reliability_results.json"
)

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

output.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8"
)

print(f"\nResults saved to: {output}")

if passed:

    print("\nVERIFICATION: PASSED")

else:

    print("\nVERIFICATION: FAILED")

    sys.exit(1)
    