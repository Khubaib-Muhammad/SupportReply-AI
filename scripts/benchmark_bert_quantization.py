import sys
import os
import gc
import json
import time
import tempfile
import statistics
from pathlib import Path

import psutil
import torch
import torch.nn as nn

from torch.ao.quantization import (
    quantize_dynamic,
    default_dynamic_qconfig
)


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.model_loader import ModelLoader
from src.predictor import BERTPredictor


process = psutil.Process(os.getpid())


def memory_mib():

    gc.collect()

    return process.memory_info().rss / 1024**2


def serialized_size_mib(model):

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "model.pth"

        torch.save(model.state_dict(), path)

        return path.stat().st_size / 1024**2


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
    "i can't access my account",
    "i would like to change my",
    "how much does shipping",
    "i have not received my",
    "please update my delivery",
    "i need to reset my",
    "can you provide my tracking",
    "i want to cancel my subscription",
    "how do i update my payment",
    "there is a problem with my invoice",
    "i would like to speak with"
]

LONG_SAMPLE = (
    "customer support order information " * 100
    + "i need help with my"
)


def benchmark(predictor, samples, repeats=3):

    predictions = {}

    latencies = []

    # Warmup
    for text in samples[:5]:

        predictor.predict(text, top_k=5)

    for _ in range(repeats):

        for text in samples:

            start = time.perf_counter()

            result = predictor.predict(
                text,
                top_k=5
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

            predictions[text] = result["predictions"]

    return {
        "predictions": predictions,
        "latency_ms": {
            "mean": statistics.mean(latencies),
            "median": statistics.median(latencies),
            "minimum": min(latencies),
            "maximum": max(latencies),
            "requests": len(latencies)
        }
    }


def compare_predictions(original, quantized):

    comparisons = []

    for text in SAMPLES:

        fp32 = original[text]

        int8 = quantized[text]

        fp32_tokens = [
            item["token"] for item in fp32
        ]

        int8_tokens = [
            item["token"] for item in int8
        ]

        top1_match = (
            bool(fp32_tokens)
            and bool(int8_tokens)
            and fp32_tokens[0] == int8_tokens[0]
        )

        overlap = (
            len(set(fp32_tokens) & set(int8_tokens))
            / 5
        )

        comparisons.append({
            "text": text,
            "fp32_top5": fp32_tokens,
            "int8_top5": int8_tokens,
            "top1_match": top1_match,
            "top5_overlap": overlap
        })

        print(
            f"{'MATCH' if top1_match else 'CHANGED':<8}"
            f" | Overlap: {overlap * 100:>5.1f}%"
            f" | {text}"
        )

    return {
        "top1_agreement_percent": (
            sum(
                item["top1_match"]
                for item in comparisons
            )
            / len(comparisons)
        ) * 100,

        "mean_top5_overlap_percent": (
            statistics.mean(
                item["top5_overlap"]
                for item in comparisons
            )
        ) * 100,

        "comparisons": comparisons
    }


def main():

    print("=" * 70)
    print("SUPPORTREPLY AI - BERT INT8 QUANTIZATION")
    print("=" * 70)

    print("PyTorch:", torch.__version__)
    print("Backend:", torch.backends.quantized.engine)
    print("CPU threads:", torch.get_num_threads())

    loader = ModelLoader()

    if loader.device.type != "cpu":

        raise RuntimeError(
            "This experiment requires CPU inference."
        )

    initial_ram = memory_mib()

    loader.load_bert()

    predictor = BERTPredictor(loader)

    fp32_ram = memory_mib()

    print("\nBENCHMARKING FP32 MODEL")

    fp32_size = serialized_size_mib(loader.bert)

    fp32_results = benchmark(
        predictor,
        SAMPLES
    )

    fp32_long = predictor.predict(
        LONG_SAMPLE,
        top_k=5
    )

    fp32_inference_ram = memory_mib()

    print(
        f"FP32 serialized size: "
        f"{fp32_size:.2f} MiB"
    )

    print(
        f"FP32 mean latency: "
        f"{fp32_results['latency_ms']['mean']:.3f} ms"
    )

    print("\nPREPARING QUANTIZATION")

    model = loader.bert

    shared_weight = (
        model.get_input_embeddings().weight
    )

    # Quantize linear layers except those sharing
    # weights with the input token embeddings.
    qconfig_spec = {}

    excluded_layers = []

    for name, module in model.named_modules():

        if isinstance(module, nn.Linear):

            if (
                module.weight.data_ptr()
                == shared_weight.data_ptr()
            ):

                excluded_layers.append(name)

            else:

                qconfig_spec[name] = (
                    default_dynamic_qconfig
                )

    print(
        "Linear layers selected:",
        len(qconfig_spec)
    )

    print(
        "Excluded shared layers:",
        excluded_layers
    )

    del shared_weight

    start = time.perf_counter()

    # In-place conversion avoids creating a complete
    # second copy of the FP32 model.
    quantize_dynamic(
        model,
        qconfig_spec=qconfig_spec,
        dtype=torch.qint8,
        inplace=True
    )

    conversion_seconds = (
        time.perf_counter() - start
    )

    model.eval()

    quantized_layers = sum(
        isinstance(
            module,
            torch.ao.nn.quantized.dynamic.Linear
        )
        for module in model.modules()
    )

    assert quantized_layers == len(qconfig_spec)

    tied_weights_preserved = (
        model.get_input_embeddings().weight.data_ptr()
        ==
        model.get_output_embeddings().weight.data_ptr()
    )

    assert tied_weights_preserved

    int8_ram = memory_mib()

    print("\nQUANTIZATION COMPLETE")

    print("Quantized layers:", quantized_layers)

    print(
        "Shared weights preserved:",
        tied_weights_preserved
    )

    print(
        f"Conversion time: "
        f"{conversion_seconds:.3f} seconds"
    )

    print("\nBENCHMARKING INT8 MODEL")

    int8_size = serialized_size_mib(model)

    int8_results = benchmark(
        predictor,
        SAMPLES
    )

    int8_long = predictor.predict(
        LONG_SAMPLE,
        top_k=5
    )

    int8_inference_ram = memory_mib()

    print("\nPREDICTION AGREEMENT")

    agreement = compare_predictions(
        fp32_results["predictions"],
        int8_results["predictions"]
    )

    fp32_latency = (
        fp32_results["latency_ms"]["mean"]
    )

    int8_latency = (
        int8_results["latency_ms"]["mean"]
    )

    size_reduction = (
        1 - int8_size / fp32_size
    ) * 100

    speedup = fp32_latency / int8_latency

    print("\n" + "=" * 70)
    print("QUANTIZATION BENCHMARK SUMMARY")
    print("=" * 70)

    print(f"FP32 size: {fp32_size:.2f} MiB")
    print(f"INT8 size: {int8_size:.2f} MiB")
    print(f"Size reduction: {size_reduction:.2f}%")

    print(f"\nFP32 latency: {fp32_latency:.3f} ms")
    print(f"INT8 latency: {int8_latency:.3f} ms")
    print(f"Speedup: {speedup:.3f}x")

    print(f"\nInitial RAM: {initial_ram:.2f} MiB")
    print(f"FP32 loaded RAM: {fp32_ram:.2f} MiB")
    print(f"INT8 converted RAM: {int8_ram:.2f} MiB")

    print(
        f"FP32 inference RAM: "
        f"{fp32_inference_ram:.2f} MiB"
    )

    print(
        f"INT8 inference RAM: "
        f"{int8_inference_ram:.2f} MiB"
    )

    print(
        f"\nTop-1 agreement: "
        f"{agreement['top1_agreement_percent']:.2f}%"
    )

    print(
        f"Mean Top-5 overlap: "
        f"{agreement['mean_top5_overlap_percent']:.2f}%"
    )

    print(
        "FP32 long input success:",
        bool(fp32_long["predictions"])
    )

    print(
        "INT8 long input success:",
        bool(int8_long["predictions"])
    )

    results = {
        "project": "SupportReply-AI",
        "experiment": "bert_dynamic_int8_quantization",
        "pytorch_version": torch.__version__,
        "quantization_backend": (
            torch.backends.quantized.engine
        ),
        "cpu_threads": torch.get_num_threads(),
        "quantized_linear_layers": quantized_layers,
        "excluded_layers": excluded_layers,
        "tied_weights_preserved": tied_weights_preserved,
        "conversion_seconds": conversion_seconds,
        "serialized_size_mib": {
            "fp32": fp32_size,
            "int8": int8_size,
            "reduction_percent": size_reduction
        },
        "memory_mib": {
            "initial": initial_ram,
            "fp32_loaded": fp32_ram,
            "fp32_after_inference": fp32_inference_ram,
            "int8_converted": int8_ram,
            "int8_after_inference": int8_inference_ram
        },
        "latency_ms": {
            "fp32": fp32_results["latency_ms"],
            "int8": int8_results["latency_ms"],
            "speedup": speedup
        },
        "prediction_agreement": agreement,
        "long_input_success": {
            "fp32": bool(fp32_long["predictions"]),
            "int8": bool(int8_long["predictions"])
        },
        "measurement_notes": [
            "Twenty unique customer support inputs.",
            "Five warmup requests per precision.",
            "Sixty measured requests per precision.",
            "In-place dynamic quantization.",
            "Shared output decoder retained in FP32.",
            "Sequential RSS measurements, not isolated peak memory.",
            "Prediction agreement is not test-set accuracy."
        ]
    }

    output = (
        ROOT
        / "results"
        / "deployment"
        / "bert_quantization_results.json"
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

    print("EXPERIMENT COMPLETE")


if __name__ == "__main__":

    main()