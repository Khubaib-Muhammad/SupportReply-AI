import sys
import time
import threading
from pathlib import Path

import streamlit as st
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

VISUALIZATION_DIR = PROJECT_ROOT / "visualizations"

st.set_page_config(
    page_title="SupportReply AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

MODEL_NAMES = [
    "Statistical N-gram",
    "FFNN",
    "RNN",
    "LSTM",
    "BERT"
]

GITHUB_URL = (
    "https://github.com/Khubaib-Muhammad/SupportReply-AI"
)

HF_MODEL_URL = (
    "https://huggingface.co/khubaib1111/supportreply-bert"
)


# ============================================================
# CACHED INFERENCE ENGINE
# ============================================================

@st.cache_resource(show_spinner=False)
def load_inference_engine():

    from src.runtime import configure_cpu_runtime

    configure_cpu_runtime()

    from src.inference import SupportReplyInference

    engine = SupportReplyInference()

    return engine, threading.Lock()


# ============================================================
# EVALUATION RESULTS
# ============================================================

evaluation_df = pd.DataFrame([
    {
        "Model": "Statistical N-gram",
        "Top-1 Accuracy (%)": 64.1283,
        "Top-5 Accuracy (%)": 88.9038,
        "Perplexity": None,
        "Prediction Task": "Next-token"
    },
    {
        "Model": "Bigram Add-k",
        "Top-1 Accuracy (%)": None,
        "Top-5 Accuracy (%)": None,
        "Perplexity": 14.6196,
        "Prediction Task": "Next-token"
    },
    {
        "Model": "FFNN",
        "Top-1 Accuracy (%)": 67.18,
        "Top-5 Accuracy (%)": 89.52,
        "Perplexity": 3.8932,
        "Prediction Task": "Next-token"
    },
    {
        "Model": "RNN",
        "Top-1 Accuracy (%)": 67.15,
        "Top-5 Accuracy (%)": 89.57,
        "Perplexity": 3.5793,
        "Prediction Task": "Next-token"
    },
    {
        "Model": "LSTM",
        "Top-1 Accuracy (%)": 69.56,
        "Top-5 Accuracy (%)": 91.49,
        "Perplexity": 3.1098,
        "Prediction Task": "Next-token"
    },
    {
        "Model": "BERT",
        "Top-1 Accuracy (%)": 87.4290,
        "Top-5 Accuracy (%)": 97.4565,
        "Perplexity": 1.5554,
        "Prediction Task": "Masked-token"
    }
])


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("💬 SupportReply AI")

    st.caption(
        "Multi-Model Language Prediction System"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Overview",
            "🚀 Live Predictions",
            "📊 Model Comparison",
            "📁 Dataset Analysis",
            "🧠 Model Architecture",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    st.markdown("### Project Resources")

    st.link_button(
        "GitHub Repository",
        GITHUB_URL,
        width="stretch"
    )

    st.link_button(
        "Hugging Face Model",
        HF_MODEL_URL,
        width="stretch"
    )

    st.caption("NLP CCP Project | BS Artificial Intelligence")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def show_visualization(filename, caption=None):

    image_path = VISUALIZATION_DIR / filename

    if image_path.exists():

        st.image(
            str(image_path),
            caption=caption,
            width="stretch"
        )

    else:

        st.warning(
            f"Visualization not found: {filename}"
        )


def run_predictions(text, selected_models, top_k):

    engine, inference_lock = load_inference_engine()

    prediction_rows = []
    performance_rows = []

    start_time = time.perf_counter()

    with inference_lock:

        # Encode input using the original preprocessing pipeline.
        from src.preprocessing import encode_context

        token_ids, tokens = encode_context(
            text,
            engine.loader.word_to_idx,
            engine.loader.context_length
        )

        results = {}

        # Statistical model
        if "Statistical N-gram" in selected_models:

            results["Statistical N-gram"] = (
                engine.statistical.predict(
                    token_ids,
                    top_k
                )
            )

        # Neural models
        for model_name in ["FFNN", "RNN", "LSTM"]:

            if model_name in selected_models:

                results[model_name] = (
                    engine.neural.predict_model(
                        model_name,
                        token_ids,
                        top_k
                    )
                )

        # BERT
        if "BERT" in selected_models:

            results["BERT"] = engine.bert.predict(
                text,
                top_k
            )

    total_time = (
        time.perf_counter() - start_time
    ) * 1000

    for model_name, result in results.items():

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

    return {
        "predictions": pd.DataFrame(prediction_rows),
        "performance": pd.DataFrame(performance_rows),
        "tokens": tokens,
        "total_time": total_time,
        "input_text": text
    }


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "🏠 Overview":

    st.title("SupportReply AI")

    st.subheader(
        "Multi-Model Language Prediction and Comparison"
    )

    st.markdown(
        """
        SupportReply AI is an educational Natural Language
        Processing project that investigates how statistical,
        neural and transformer-based language models predict
        tokens in customer-support text.

        The system provides an interactive environment for
        exploring model predictions, evaluation metrics and
        computational performance.
        """
    )

    st.divider()

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Dataset Records", "26,872")
    col2.metric("Model Approaches", "5")
    col3.metric("Categories", "11")
    col4.metric("Vocabulary", "3,910")
    col5.metric("Context Length", "20")

    st.divider()

    st.header("Implemented Models")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            ### Statistical and Neural Models

            - Statistical N-gram
            - Feedforward Neural Network (FFNN)
            - Recurrent Neural Network (RNN)
            - Long Short-Term Memory (LSTM)

            These models perform next-token prediction.
            """
        )

    with col2:

        st.markdown(
            """
            ### Transformer Model

            - Fine-tuned BERT
            - Contextual language representation
            - Masked-token prediction
            - Domain-specific fine-tuning
            """
        )

    st.info(
        "BERT performs masked-token prediction, which differs "
        "from the autoregressive next-token prediction task."
    )

    st.header("Experimental Highlights")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "LSTM Top-1 Accuracy",
        "69.56%"
    )

    col2.metric(
        "LSTM Perplexity",
        "3.110"
    )

    col3.metric(
        "BERT Masked-token Accuracy",
        "87.43%"
    )

    st.caption(
        "BERT and LSTM results represent different prediction "
        "tasks and are not directly equivalent."
    )

    st.header("System Architecture")

    st.code(
        """
User Input
    |
    v
Text Preprocessing
    |
    +--> Statistical N-gram
    |
    +--> FFNN
    |
    +--> RNN
    |
    +--> LSTM
    |
    +--> Fine-tuned BERT
    |
    v
Token Predictions
    |
    v
Performance Comparison
        """,
        language="text"
    )


# ============================================================
# PAGE 2: LIVE PREDICTIONS
# ============================================================

elif page == "🚀 Live Predictions":

    st.title("🚀 Live Token Predictions")

    st.markdown(
        """
        Enter customer-support text and explore predictions
        from the trained language models.
        """
    )

    examples = [
        "i need help with my order",
        "how can i cancel my",
        "i would like to request a",
        "can you tell me the status of",
        "i have a problem with my",
        "how do i change my"
    ]

    if "prediction_input" not in st.session_state:

        st.session_state.prediction_input = examples[0]

    selected_example = st.selectbox(
        "Example sentences",
        examples
    )

    if st.button("Use Example"):

        st.session_state.prediction_input = selected_example

    input_text = st.text_area(
        "Customer Support Text",
        key="prediction_input",
        height=120,
        max_chars=300
    )

    selected_models = st.multiselect(
        "Select Models",
        MODEL_NAMES,
        default=[
            name for name in MODEL_NAMES
            if name != "BERT"
        ],
        help=(
            "BERT is available on demand. "
            "Its first prediction may take longer "
            "because the model is loaded when selected."
        )
    )

    st.caption(
        "BERT is optional by default to reduce initial "
        "memory consumption. Select it to compare all five models."
    )

    top_k = st.slider(
        "Number of Predictions",
        min_value=1,
        max_value=10,
        value=5
    )

    st.caption(
        "The input length is limited to reduce the risk of "
        "BERT truncating its appended mask token."
    )

    if st.button(
        "Generate Predictions",
        type="primary",
        width="stretch"
    ):

        if not input_text.strip():

            st.warning("Please enter some text.")

        elif not selected_models:

            st.warning("Select at least one model.")

        else:

            try:

                with st.spinner(
                    "Loading models and generating predictions..."
                ):

                    result = run_predictions(
                        input_text.strip(),
                        selected_models,
                        top_k
                    )

                st.session_state.prediction_result = result

            except Exception as error:

                st.session_state.pop(
                    "prediction_result",
                    None
                )

                st.error(
                    f"Prediction failed: {error}"
                )

    if "prediction_result" in st.session_state:

        result = st.session_state.prediction_result

        predictions_df = result["predictions"]

        performance_df = result["performance"]

        st.success("Predictions generated successfully.")

        st.write("Processed input:", result["input_text"])

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Models Executed",
            len(performance_df)
        )

        col2.metric(
            "Total Predictions",
            len(predictions_df)
        )

        col3.metric(
            "Prediction Pipeline Time",
            f"{result['total_time']:.2f} ms"
        )

        with st.expander("View Preprocessed Tokens"):

            st.write(result["tokens"])

        st.header("Prediction Results")

        if not predictions_df.empty:

            st.dataframe(
                predictions_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Score": st.column_config.NumberColumn(
                        format="%.8f"
                    )
                }
            )

            st.header("Top-1 Predictions")

            top1_df = predictions_df[
                predictions_df["Rank"] == 1
            ]

            if not top1_df.empty:

                columns = st.columns(len(top1_df))

                for column, (_, row) in zip(
                    columns,
                    top1_df.iterrows()
                ):

                    column.metric(
                        row["Model"],
                        str(row["Suggested Token"])
                    )

        st.header("Inference Performance")

        st.dataframe(
            performance_df,
            hide_index=True,
            width="stretch"
        )

        if not performance_df.empty:

            st.bar_chart(
                performance_df.set_index("Model")[
                    "Inference Time (ms)"
                ]
            )

        st.download_button(
            label="Download Predictions CSV",
            data=predictions_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="supportreply_predictions.csv",
            mime="text/csv"
        )

        st.info(
            "Prediction scores are model-specific. Inference "
            "times are measured on the machine hosting the "
            "application and exclude initial model loading."
        )


# ============================================================
# PAGE 3: MODEL COMPARISON
# ============================================================

elif page == "📊 Model Comparison":

    st.title("📊 Experimental Model Comparison")

    st.markdown(
        """
        Explore the recorded test-set evaluation results
        obtained during the original model experiments.
        """
    )

    next_token_df = evaluation_df[
        evaluation_df["Prediction Task"] == "Next-token"
    ]

    bert_df = evaluation_df[
        evaluation_df["Prediction Task"] == "Masked-token"
    ]

    st.header("Next-Token Prediction Results")

    st.dataframe(
        next_token_df,
        hide_index=True,
        width="stretch"
    )

    st.subheader("Top-1 and Top-5 Accuracy")

    accuracy_df = next_token_df.dropna(
        subset=["Top-1 Accuracy (%)"]
    )

    st.bar_chart(
        accuracy_df.set_index("Model")[
            [
                "Top-1 Accuracy (%)",
                "Top-5 Accuracy (%)"
            ]
        ]
    )

    st.subheader("Perplexity Comparison")

    perplexity_df = next_token_df.dropna(
        subset=["Perplexity"]
    )

    st.bar_chart(
        perplexity_df.set_index("Model")[
            "Perplexity"
        ]
    )

    st.caption(
        "Lower perplexity indicates better prediction of the "
        "observed tokens under the corresponding evaluation."
    )

    st.divider()

    st.header("BERT Masked-Token Evaluation")

    bert_comparison = pd.DataFrame({
        "Model": [
            "Pretrained BERT",
            "Fine-tuned BERT"
        ],
        "Top-1 Accuracy (%)": [
            57.82,
            87.4290
        ],
        "Top-5 Accuracy (%)": [
            79.02,
            97.4565
        ],
        "Masked-token Perplexity": [
            7.599,
            1.5554
        ]
    })

    st.dataframe(
        bert_comparison,
        hide_index=True,
        width="stretch"
    )

    st.bar_chart(
        bert_comparison.set_index("Model")[
            [
                "Top-1 Accuracy (%)",
                "Top-5 Accuracy (%)"
            ]
        ]
    )

    st.bar_chart(
        bert_comparison.set_index("Model")[
            "Masked-token Perplexity"
        ]
    )

    st.warning(
        "BERT uses a different prediction objective and "
        "tokenization scheme. Its metrics are presented "
        "separately from the next-token models."
    )

    with st.expander("Evaluation Notes"):

        st.markdown(
            """
            - Stupid Backoff uses non-normalized ranking scores.
            - Conventional perplexity is not reported for
              Stupid Backoff.
            - The Add-k bigram uses k = 0.003.
            - LSTM achieved the best recorded results among
              the three neural next-token models.
            - BERT evaluation uses 17,771 selected test examples.
            - All displayed evaluation results come from the
              original saved project experiments.
            """
        )


# ============================================================
# PAGE 4: DATASET ANALYSIS
# ============================================================

elif page == "📁 Dataset Analysis":

    st.title("📁 Dataset Exploration")

    st.markdown(
        """
        **Dataset:** Bitext Customer Support LLM Chatbot
        Training Dataset

        The dataset contains customer-support instructions,
        responses, categories and intents.
        """
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", "26,872")
    col2.metric("Training", "21,546")
    col3.metric("Validation", "2,657")
    col4.metric("Testing", "2,669")

    st.header("Dataset Split")

    split_df = pd.DataFrame({
        "Split": [
            "Training",
            "Validation",
            "Testing"
        ],
        "Records": [
            21546,
            2657,
            2669
        ]
    })

    st.bar_chart(
        split_df.set_index("Split")
    )

    st.info(
        "The dataset was split using normalized instruction "
        "groups to reduce leakage across dataset partitions."
    )

    st.header("Dataset Overview")

    show_visualization(
        "13_dataset_overview.png",
        "Dataset overview"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Category Distribution")

        show_visualization(
            "09_category_distribution.png"
        )

    with col2:

        st.subheader("Intent Distribution")

        show_visualization(
            "10_intent_distribution.png"
        )

    st.subheader("Response Length Distribution")

    show_visualization(
        "11_response_length_distribution.png"
    )

    st.subheader("Most Frequent Words")

    show_visualization(
        "12_top20_frequent_words.png"
    )

    st.warning(
        "The dataset contains synthetic and template-generated "
        "customer-support examples. Experimental performance "
        "should not be assumed to represent real-world conversations."
    )


# ============================================================
# PAGE 5: MODEL ARCHITECTURE
# ============================================================

elif page == "🧠 Model Architecture":

    st.title("🧠 Language Model Architectures")

    model = st.selectbox(
        "Explore a Model",
        MODEL_NAMES
    )

    if model == "Statistical N-gram":

        st.header("Statistical N-gram")

        st.markdown(
            """
            N-gram models estimate token likelihoods using
            observed token sequences and frequency counts.

            The application uses Stupid Backoff to search
            progressively shorter contexts when longer
            contexts are unavailable.
            """
        )

        st.code(
            """
Input Context
      |
      v
Fourgram Lookup
      |
      v
Trigram Backoff
      |
      v
Bigram Backoff
      |
      v
Unigram Backoff
      |
      v
Ranked Predictions
            """,
            language="text"
        )

        st.metric("Backoff Alpha", "0.4")

    elif model == "FFNN":

        st.header("Feedforward Neural Network")

        st.code(
            """
20 Input Tokens
      |
Embedding Layer (128)
      |
Flatten (2560)
      |
Linear Layer (256)
      |
ReLU + Dropout
      |
Output Layer (3910)
      |
Softmax
            """,
            language="text"
        )

        st.write(
            "FFNN learns a fixed-context mapping from input "
            "tokens to a vocabulary probability distribution."
        )

    elif model == "RNN":

        st.header("Recurrent Neural Network")

        st.code(
            """
20 Input Tokens
      |
Embedding Layer (128)
      |
Recurrent Layer (256)
      |
Final Hidden State
      |
Dropout
      |
Output Layer (3910)
      |
Softmax
            """,
            language="text"
        )

        st.write(
            "RNN processes the input sequentially and "
            "maintains a hidden representation of context."
        )

    elif model == "LSTM":

        st.header("Long Short-Term Memory")

        st.code(
            """
20 Input Tokens
      |
Embedding Layer (128)
      |
LSTM Layer (256)
      |
Final Sequence Output
      |
Dropout
      |
Output Layer (3910)
      |
Softmax
            """,
            language="text"
        )

        st.write(
            "LSTM uses gated memory mechanisms to retain "
            "and update information across token sequences."
        )

    elif model == "BERT":

        st.header("Fine-tuned BERT")

        st.code(
            """
Customer Support Text
      |
WordPiece Tokenization
      |
Append Mask Token
      |
BERT Encoder
      |
Masked Language Model Head
      |
Token Probability Distribution
      |
Ranked Predictions
            """,
            language="text"
        )

        st.write(
            "BERT uses contextual transformer representations "
            "to predict a masked token."
        )

        st.link_button(
            "View Fine-tuned Model",
            HF_MODEL_URL
        )

    if model in ["FFNN", "RNN", "LSTM"]:

        st.subheader("Model Configuration")

        configuration_df = pd.DataFrame({
            "Parameter": [
                "Vocabulary Size",
                "Context Length",
                "Embedding Dimension",
                "Hidden Dimension",
                "Dropout"
            ],
            "Value": [
                "3910",
                "20",
                "128",
                "256",
                "0.2"
            ]
        })

        st.dataframe(
            configuration_df,
            hide_index=True,
            width="stretch"
        )


# ============================================================
# PAGE 6: ABOUT PROJECT
# ============================================================

elif page == "ℹ️ About Project":

    st.title("ℹ️ About SupportReply AI")

    st.markdown(
        """
        ## Project Information

        **Project:** SupportReply AI

        **Domain:** Natural Language Processing

        **Programme:** BS Artificial Intelligence

        **Institution:** Bahria University Islamabad

        **Project Type:** Complex Computing Problem (CCP)

        ## Developed By

        - Khubaib Muhammad
        - Kashan Maqsood

        ## Project Objectives

        - Investigate statistical language modelling.
        - Implement neural next-token prediction models.
        - Fine-tune a transformer-based language model.
        - Compare model performance.
        - Develop interactive prediction interfaces.
        - Demonstrate reproducible AI experimentation.

        ## Technology Stack

        Python, PyTorch, Hugging Face Transformers,
        Gradio, Streamlit, NumPy, Pandas and Kaggle.

        ## Limitations

        - Models are specialized for customer-support text.
        - Performance may decrease outside the training domain.
        - BERT and next-token models use different objectives.
        - Model scores are not directly comparable.
        - Inference performance depends on available hardware.
        - Initial BERT retrieval requires internet connectivity.
        - This is an academic prototype, not a production chatbot.
        """
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.link_button(
            "GitHub Repository",
            GITHUB_URL,
            width="stretch"
        )

    with col2:

        st.link_button(
            "Hugging Face Model",
            HF_MODEL_URL,
            width="stretch"
        )

    report_path = (
        PROJECT_ROOT
        / "report"
        / "SupportReply-AI-Polished-Report.pdf"
    )

    if report_path.exists():

        st.download_button(
            "Download Technical Report",
            data=report_path.read_bytes(),
            file_name="SupportReply-AI-Report.pdf",
            mime="application/pdf",
            width="stretch"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "SupportReply AI | NLP Research and Educational Prototype"
)
