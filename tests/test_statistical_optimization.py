import sys
import ast
import time
import json
import random
import statistics
import subprocess
from pathlib import Path


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.model_loader import ModelLoader
from src.preprocessing import encode_context
from src.predictor import StatisticalPredictor


BASELINE_COMMIT = "86d3916"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "deployment"
    / "statistical_optimization_results.json"
)


# ============================================================
# LOAD ORIGINAL PREDICTOR FROM GIT
# ============================================================

def load_baseline_predictor():

    source = subprocess.check_output(
        [
            "git",
            "show",
            f"{BASELINE_COMMIT}:src/predictor.py"
        ],
        cwd=PROJECT_ROOT
    ).decode("utf-8-sig")

    tree = ast.parse(source)

    for node in tree.body:

        if isinstance(node, ast.ClassDef):

            if node.name == "StatisticalPredictor":

                class_source = ast.get_source_segment(
                    source,
                    node
                )

                namespace = {
                    "time": time
                }

                exec(class_source, namespace)

                return namespace["StatisticalPredictor"]

    raise RuntimeError(
        "Original StatisticalPredictor was not found."
    )


# ============================================================
# INITIALIZE MODELS
# ============================================================

print("=" * 65)
print("STATISTICAL MODEL OPTIMIZATION TEST")
print("=" * 65)

loader = ModelLoader()

loader.load_statistical_models()

BaselinePredictor = load_baseline_predictor()

baseline = BaselinePredictor(loader)

optimized = StatisticalPredictor(loader)


# ============================================================
# TEST CASES
# ============================================================

samples = [
    "i need help with my order",
    "i would like to request a",
    "how can i cancel my",
    "can you tell me the status of",
    "i have a problem with my",
    "how do i change my",
    "where is my",
    "please help me with",
    "i want to return",
    "how much does",
    "can i get a refund",
    "my payment was",
    "i forgot my",
    "i cannot access my",
    "please update my",
    "order",
    "refund",
    "help",
    "hello",
    "thank you",
    "!!!",
    "12345",
    "unknownwordxyz",
    "unknownwordxyz unknownwordabc",
    "I NEED HELP WITH MY ORDER",
    "i can't access my account"
]

rng = random.Random(42)

valid_words = [
    word
    for word in loader.word_to_idx
    if any(char.isalnum() for char in word)
    and not word.startswith("<")
]

for _ in range(30):

    length = rng.randint(1, 12)

    text = " ".join(
        rng.choices(valid_words, k=length)
    )

    samples.append(text)


# ============================================================
# PREDICTION EQUIVALENCE
# ============================================================

total_tests = 0
passed_tests = 0

failures = []

baseline_times = []
optimized_times = []

top_k_values = [1, 5, 10]

print("\nRunning prediction equivalence tests...")

for text in samples:

    token_ids, _ = encode_context(
        text,
        loader.word_to_idx,
        loader.context_length
    )

    for top_k in top_k_values:

        original_result = baseline.predict(
            token_ids,
            top_k
        )

        optimized_result = optimized.predict(
            token_ids,
            top_k
        )

        total_tests += 1

        baseline_times.append(
            original_result["inference_time_ms"]
        )

        optimized_times.append(
            optimized_result["inference_time_ms"]
        )

        original_predictions = (
            original_result["predictions"]
        )

        optimized_predictions = (
            optimized_result["predictions"]
        )

        if original_predictions == optimized_predictions:

            passed_tests += 1

        else:

            failures.append({
                "text": text,
                "top_k": top_k,
                "baseline": original_predictions,
                "optimized": optimized_predictions
            })

            print(
                f"FAILED: {text} | top_k={top_k}"
            )


# ============================================================
# PERFORMANCE SUMMARY
# ============================================================

baseline_mean = statistics.mean(baseline_times)

optimized_mean = statistics.mean(optimized_times)

speedup = baseline_mean / optimized_mean

latency_reduction = (
    (baseline_mean - optimized_mean)
    / baseline_mean
) * 100

equivalence = (
    passed_tests / total_tests
) * 100


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 65)
print("OPTIMIZATION RESULTS")
print("=" * 65)

print(f"Input samples: {len(samples)}")
print(f"Total tests: {total_tests}")
print(f"Passed tests: {passed_tests}")
print(f"Failed tests: {len(failures)}")

print(
    f"Prediction equivalence: {equivalence:.2f}%"
)

print("\nLATENCY")

print(
    f"Baseline mean: {baseline_mean:.3f} ms"
)

print(
    f"Optimized mean: {optimized_mean:.3f} ms"
)

print(
    f"Baseline median: "
    f"{statistics.median(baseline_times):.3f} ms"
)

print(
    f"Optimized median: "
    f"{statistics.median(optimized_times):.3f} ms"
)

print(f"Speedup: {speedup:.2f}x")

print(
    f"Latency reduction: {latency_reduction:.2f}%"
)


# ============================================================
# SAVE RESULTS
# ============================================================

results = {
    "project": "SupportReply-AI",
    "baseline_commit": BASELINE_COMMIT,
    "optimization": "statistical_predictor",
    "input_samples": len(samples),
    "top_k_values": top_k_values,
    "total_tests": total_tests,
    "passed_tests": passed_tests,
    "failed_tests": len(failures),
    "prediction_equivalence_percent": equivalence,
    "baseline_mean_ms": baseline_mean,
    "optimized_mean_ms": optimized_mean,
    "baseline_median_ms": statistics.median(
        baseline_times
    ),
    "optimized_median_ms": statistics.median(
        optimized_times
    ),
    "speedup": speedup,
    "latency_reduction_percent": latency_reduction,
    "failures": failures
}

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_PATH.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8"
)

print("\nResults saved to:")

print(OUTPUT_PATH)

if failures:

    print("\nVERIFICATION: FAILED")

    sys.exit(1)

else:

    print("\nVERIFICATION: PASSED")