
import sys
from pathlib import Path

import gradio as gr
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import SupportReplyInference


# ============================================================
# INITIALIZE INFERENCE ENGINE
# ============================================================

print("=" * 60)
print("STARTING SUPPORTREPLY AI")
print("=" * 60)

engine = SupportReplyInference()

print("All five models loaded successfully.")
print("Application ready.")


# ============================================================
# MODEL EVALUATION RESULTS
# ============================================================

evaluation_data = [
    {
        "Model": "Stupid Backoff (N-gram)",
        "Top-1 Accuracy (%)": 64.1283,
        "Top-5 Accuracy (%)": 88.9038,
        "Perplexity": "N/A"
    },
    {
        "Model": "Bigram Add-k (k=0.003)",
        "Top-1 Accuracy (%)": "N/A",
        "Top-5 Accuracy (%)": "N/A",
        "Perplexity": "14.6196"
    },
    {
        "Model": "FFNN",
        "Top-1 Accuracy (%)": 67.18,
        "Top-5 Accuracy (%)": 89.52,
        "Perplexity": "3.8932"
    },
    {
        "Model": "RNN",
        "Top-1 Accuracy (%)": 67.15,
        "Top-5 Accuracy (%)": 89.57,
        "Perplexity": "3.5793"
    },
    {
        "Model": "LSTM",
        "Top-1 Accuracy (%)": 69.56,
        "Top-5 Accuracy (%)": 91.49,
        "Perplexity": "3.1098"
    },
    {
        "Model": "Fine-tuned BERT",
        "Top-1 Accuracy (%)": 87.4290,
        "Top-5 Accuracy (%)": 97.4565,
        "Perplexity": "1.5554*"
    }
]

evaluation_df = pd.DataFrame(evaluation_data)


# ============================================================
# CHART 1: INFERENCE TIME COMPARISON
# ============================================================

def create_performance_chart(performance_df):

    if performance_df.empty:
        return None

    chart_df = performance_df.sort_values(
        "Inference Time (ms)",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.barh(
        chart_df["Model"],
        chart_df["Inference Time (ms)"]
    )

    ax.set_title(
        "Model Inference Time Comparison",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Inference Time (milliseconds)")
    ax.set_ylabel("Language Model")

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.4
    )

    ax.set_axisbelow(True)

    for bar in bars:

        width = bar.get_width()

        ax.text(
            width,
            bar.get_y() + bar.get_height() / 2,
            f" {width:.3f} ms",
            va="center",
            fontsize=9
        )

    fig.tight_layout()

    return fig


# ============================================================
# CHART 2: TOP-1 PREDICTION COMPARISON
# ============================================================

def create_top1_chart(predictions_df):

    if predictions_df.empty:
        return None

    top1_df = predictions_df[
        predictions_df["Rank"] == 1
    ].copy()

    if top1_df.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, 5))

    positions = range(len(top1_df))

    bars = ax.bar(
        positions,
        [1] * len(top1_df)
    )

    ax.set_xticks(list(positions))

    ax.set_xticklabels(
        top1_df["Model"],
        rotation=15,
        ha="right"
    )

    ax.set_ylim(0, 1.4)

    ax.set_title(
        "Top-1 Prediction Comparison",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_ylabel("Highest-Ranked Prediction")
    ax.set_yticks([])

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    for bar, token in zip(
        bars,
        top1_df["Suggested Token"]
    ):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            1.04,
            str(token),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold"
        )

    fig.tight_layout()

    return fig


# ============================================================
# CHART 3: MODEL ACCURACY COMPARISON
# ============================================================

def create_accuracy_chart(dataframe):

    if dataframe.empty:
        return None

    chart_df = dataframe.copy()

    # Convert unavailable values to NaN.
    # Matplotlib will leave those bars empty.
    chart_df["Top-1 Accuracy (%)"] = pd.to_numeric(
        chart_df["Top-1 Accuracy (%)"],
        errors="coerce"
    )

    chart_df["Top-5 Accuracy (%)"] = pd.to_numeric(
        chart_df["Top-5 Accuracy (%)"],
        errors="coerce"
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    x = range(len(chart_df))
    width = 0.35

    top1 = chart_df["Top-1 Accuracy (%)"]
    top5 = chart_df["Top-5 Accuracy (%)"]

    bars1 = ax.bar(
        [i - width / 2 for i in x],
        top1,
        width,
        label="Top-1 Accuracy"
    )

    bars2 = ax.bar(
        [i + width / 2 for i in x],
        top5,
        width,
        label="Top-5 Accuracy"
    )

    ax.set_title(
        "Model Accuracy Comparison",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Language Model")

    ax.set_xticks(list(x))

    ax.set_xticklabels(
        chart_df["Model"],
        rotation=20,
        ha="right"
    )

    ax.set_ylim(0, 110)

    ax.legend()

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    ax.set_axisbelow(True)

    ax.bar_label(
        bars1,
        fmt="%.1f%%",
        padding=3,
        fontsize=8
    )

    ax.bar_label(
        bars2,
        fmt="%.1f%%",
        padding=3,
        fontsize=8
    )

    fig.tight_layout()

    return fig


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def generate_predictions(text):

    if not text or not text.strip():

        return (
            "Please enter a sentence.",
            pd.DataFrame(),
            pd.DataFrame(),
            None,
            None,
            "No predictions available."
        )

    try:

        results = engine.predict(
            text.strip(),
            top_k=5
        )

        prediction_rows = []
        performance_rows = []

        # Collect predictions and inference times.
        for model_name, result in results["models"].items():

            for rank, prediction in enumerate(
                result["predictions"],
                start=1
            ):

                prediction_rows.append({
                    "Model": model_name,
                    "Rank": rank,
                    "Suggested Token": prediction["token"],
                    "Score": prediction["score"],
                    "Score Type": prediction.get(
                        "score_type",
                        "Model score"
                    )
                })

            performance_rows.append({
                "Model": model_name,
                "Inference Time (ms)": round(
                    result["inference_time_ms"],
                    3
                ),
                "Prediction Type": result.get(
                    "prediction_type",
                    "next-token prediction"
                )
            })

        predictions_df = pd.DataFrame(
            prediction_rows
        )

        performance_df = pd.DataFrame(
            performance_rows
        )

        performance_fig = create_performance_chart(
            performance_df
        )

        top1_fig = create_top1_chart(
            predictions_df
        )

        summary = (
            f"Successfully generated predictions for "
            f"{len(results['models'])} models."
        )

        input_summary = (
            f"**Input:** {results['input_text']}"
        )

        return (
            summary,
            predictions_df,
            performance_df,
            performance_fig,
            top1_fig,
            input_summary
        )

    except Exception as error:

        print(f"Prediction error: {error}")

        return (
            f"Prediction error: {str(error)}",
            pd.DataFrame(),
            pd.DataFrame(),
            None,
            None,
            "Prediction failed."
        )


# ============================================================
# GRADIO INTERFACE
# ============================================================

with gr.Blocks(
    title="SupportReply AI",
    theme=gr.themes.Soft()
) as demo:

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    gr.Markdown(
        """
        # SupportReply AI

        ### Multi-Model Next-Token Prediction and Comparison

        Explore five language-modeling approaches using
        customer-support text.

        **Models:** Statistical N-gram, FFNN, RNN, LSTM and BERT.
        """
    )

    # --------------------------------------------------------
    # INPUT SECTION
    # --------------------------------------------------------

    with gr.Row():

        with gr.Column(scale=2):

            input_text = gr.Textbox(
                label="Enter Customer Support Text",
                placeholder="Example: i need help with my order",
                lines=3
            )

            predict_button = gr.Button(
                "Generate Predictions",
                variant="primary"
            )

        with gr.Column(scale=1):

            gr.Markdown(
                """
                ### How it works

                - Statistical N-gram predicts the next token.
                - FFNN predicts the next token.
                - RNN predicts the next token.
                - LSTM predicts the next token.
                - BERT predicts a masked token using context.

                All five models receive the same input text.

                **Note:** BERT uses a different prediction task.

                Inference times are measured locally.
                """
            )

    # --------------------------------------------------------
    # STATUS AND INPUT SUMMARY
    # --------------------------------------------------------

    status_output = gr.Markdown()

    input_summary = gr.Markdown()

    # --------------------------------------------------------
    # PREDICTION RESULTS
    # --------------------------------------------------------

    gr.Markdown("## Prediction Results")

    predictions_output = gr.Dataframe(
        headers=[
            "Model",
            "Rank",
            "Suggested Token",
            "Score",
            "Score Type"
        ],
        label="Top-5 Predictions",
        interactive=False
    )

    # --------------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------------

    gr.Markdown("## Model Performance")

    performance_output = gr.Dataframe(
        headers=[
            "Model",
            "Inference Time (ms)",
            "Prediction Type"
        ],
        label="Inference Time Comparison",
        interactive=False
    )

    performance_chart = gr.Plot(
        label="Visual Inference Time Comparison"
    )

    # --------------------------------------------------------
    # PREDICTION COMPARISON
    # --------------------------------------------------------

    gr.Markdown("## Prediction Comparison")

    top1_chart = gr.Plot(
        label="Top-1 Prediction Comparison"
    )

    # --------------------------------------------------------
    # EVALUATION RESULTS
    # --------------------------------------------------------

    gr.Markdown("## Model Evaluation Results")

    evaluation_output = gr.Dataframe(
        value=evaluation_df,
        label="Test Dataset Evaluation Metrics",
        interactive=False
    )

    accuracy_chart = gr.Plot(
        value=create_accuracy_chart(evaluation_df),
        label="Top-1 and Top-5 Accuracy Comparison"
    )

    gr.Markdown(
        """
        ### Evaluation Notes

        **Statistical models**

        - Stupid Backoff uses non-normalized ranking scores.
          Standard perplexity is therefore not reported.
        - Stupid Backoff accuracy: 296,409 test predictions.
        - Bigram Add-k uses k = 0.003.
        - Bigram Add-k test perplexity: 14.6196.
        - Add-k accuracy is shown as N/A because no corresponding
          final accuracy result is recorded.

        **Neural models**

        - FFNN, RNN and LSTM perform next-token prediction.
        - Their test results are based on the saved neural
          experiment results.

        **BERT**

        - Fine-tuned BERT performs masked-token prediction.
        - BERT evaluation uses 17,771 selected test examples.
        - Its perplexity is for masked-token prediction.

        **Important comparison limitation**

        BERT's masked-token task is different from next-token
        prediction. Its metrics should not be interpreted as a
        directly equivalent comparison with the other models.

        Perplexity values are also meaningful only in the context
        of their respective evaluation tasks and tokenization.
        """
    )

    # --------------------------------------------------------
    # BUTTON EVENT
    # --------------------------------------------------------

    predict_button.click(
        fn=generate_predictions,
        inputs=[input_text],
        outputs=[
            status_output,
            predictions_output,
            performance_output,
            performance_chart,
            top1_chart,
            input_summary
        ]
    )

    # --------------------------------------------------------
    # ENTER KEY EVENT
    # --------------------------------------------------------

    input_text.submit(
        fn=generate_predictions,
        inputs=[input_text],
        outputs=[
            status_output,
            predictions_output,
            performance_output,
            performance_chart,
            top1_chart,
            input_summary
        ]
    )

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    gr.Markdown(
        """
        ---

        **SupportReply AI | NLP Course Project**

        Five language-modeling approaches for customer-support
        next-token and masked-token prediction.

        Prediction scores are model-specific and should not be
        directly compared across different model architectures.

        Inference times are individual local measurements and
        may vary depending on system load and model warm-up.
        """
    )


# ============================================================
# LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
