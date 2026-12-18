import os
import sys
import json
import time
import argparse
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

SAMPLES = [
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

CONFIGURATIONS = [
    (1, 1),
    (2, 1),
    (3, 1),
    (4, 1),
    (4, 4)
]


def summarize(values):

    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values)
    }


def run_worker(threads, interop):

    import psutil
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(interop)

    from src.inference import SupportReplyInference

    process = psutil.Process(os.getpid())

    start = time.perf_counter()

    engine = SupportReplyInference(
        eager_load=True
    )

    initialization_seconds = (
        time.perf_counter() - start
    )

    # Warm up all five models.
    for text in SAMPLES[:5]:

        engine.predict(
            text,
            top_k=5
        )

    pipeline_latencies = []

    model_latencies = {
        name: []
        for name in engine.MODEL_NAMES
    }

    # Thirty measured requests.
    for _ in range(3):

        for text in SAMPLES:

            start = time.perf_counter()

            result = engine.predict(
                text,
                top_k=5
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            pipeline_latencies.append(elapsed)

            assert len(result["models"]) == 5

            for name, model_result in result["models"].items():

                assert model_result["predictions"]

                model_latencies[name].append(
                    model_result["inference_time_ms"]
                )

    output = {
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "initialization_seconds": initialization_seconds,
        "requests": len(pipeline_latencies),
        "pipeline_latency_ms": summarize(
            pipeline_latencies
        ),
        "model_latency_ms": {
            name: summarize(values)
            for name, values in model_latencies.items()
        },
        "final_rss_mib": (
            process.memory_info().rss / 1024**2
        )
    }

    print("RESULT_JSON=" + json.dumps(output))


def main():

    print("=" * 75)
    print("SUPPORTREPLY AI - CPU THREAD BENCHMARK")
    print("=" * 75)

    results = []

    for threads, interop in CONFIGURATIONS:

        print(
            f"\nTesting threads={threads}, "
            f"interop={interop}",
            flush=True
        )

        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--threads",
            str(threads),
            "--interop",
            str(interop)
        ]

        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        if completed.returncode != 0:

            print(completed.stdout)
            print(completed.stderr)

            raise RuntimeError(
                "Benchmark worker failed."
            )

        result_line = next(
            line
            for line in completed.stdout.splitlines()
            if line.startswith("RESULT_JSON=")
        )

        result = json.loads(
            result_line.split("=", 1)[1]
        )

        results.append(result)

        print(
            "Mean pipeline latency:",
            round(
                result["pipeline_latency_ms"]["mean"],
                3
            ),
            "ms"
        )

        print(
            "Mean BERT latency:",
            round(
                result["model_latency_ms"]["BERT"]["mean"],
                3
            ),
            "ms"
        )

        print(
            "RAM:",
            round(result["final_rss_mib"], 2),
            "MiB"
        )

    ranked = sorted(
        results,
        key=lambda item: (
            item["pipeline_latency_ms"]["mean"]
        )
    )

    print("\n" + "=" * 75)
    print("CPU THREAD BENCHMARK SUMMARY")
    print("=" * 75)

    print(
        f"{'Threads':<10}"
        f"{'Interop':<10}"
        f"{'Mean ms':>12}"
        f"{'Median ms':>12}"
        f"{'BERT ms':>12}"
        f"{'RAM MiB':>12}"
    )

    for result in ranked:

        print(
            f"{result['threads']:<10}"
            f"{result['interop_threads']:<10}"
            f"{result['pipeline_latency_ms']['mean']:>12.3f}"
            f"{result['pipeline_latency_ms']['median']:>12.3f}"
            f"{result['model_latency_ms']['BERT']['mean']:>12.3f}"
            f"{result['final_rss_mib']:>12.2f}"
        )

    best = ranked[0]

    baseline = next(
        result
        for result in results
        if result["threads"] == 4
        and result["interop_threads"] == 4
    )

    speedup = (
        baseline["pipeline_latency_ms"]["mean"]
        / best["pipeline_latency_ms"]["mean"]
    )

    print("\nBEST CONFIGURATION")

    print("Threads:", best["threads"])

    print(
        "Interop threads:",
        best["interop_threads"]
    )

    print(f"Speedup over 4/4: {speedup:.3f}x")

    output = {
        "project": "SupportReply-AI",
        "experiment": "cpu_thread_optimization",
        "configurations": results,
        "best_configuration": best,
        "speedup_over_default": speedup,
        "measurement_notes": [
            "Each configuration used a fresh Python process.",
            "All five models used for every request.",
            "Five warmup requests per configuration.",
            "Thirty measured requests per configuration.",
            "Original FP32 BERT retained.",
            "RSS sampled after inference.",
            "Configurations tested sequentially."
        ]
    }

    path = (
        ROOT
        / "results"
        / "deployment"
        / "cpu_thread_benchmark.json"
    )

    path.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {path}")

    print("BENCHMARK COMPLETE")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--worker",
        action="store_true"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4
    )

    parser.add_argument(
        "--interop",
        type=int,
        default=4
    )

    args = parser.parse_args()

    if args.worker:

        run_worker(
            args.threads,
            args.interop
        )

    else:

        main()