# SupportReply AI
### Multi-Model Next-Token Prediction and Comparison

SupportReply AI is an educational Natural Language Processing (NLP) project that explores and compares five language-modeling approaches using customer-support text.

The application provides an interactive interface where users enter customer-support text and receive prediction suggestions from five different models.

## Project Overview

The project investigates how statistical, recurrent neural, and transformer-based models learn language patterns and generate token predictions.

**Five approaches are implemented:**

1. Statistical N-gram Language Model
2. Feedforward Neural Network (FFNN)
3. Recurrent Neural Network (RNN)
4. Long Short-Term Memory (LSTM)
5. Bidirectional Encoder Representations from Transformers (BERT)

The application displays prediction suggestions, model scores, inference times, and evaluation metrics.

## Models Implemented

| Model | Approach | Prediction Task |
|---|---|---|
| Statistical N-gram | Statistical language modeling | Next-token prediction |
| FFNN | Feedforward neural network | Next-token prediction |
| RNN | Recurrent neural network | Next-token prediction |
| LSTM | Recurrent neural network with memory cells | Next-token prediction |
| BERT | Transformer-based masked language modeling | Masked-token prediction |

**Important:** BERT performs masked-token prediction rather than conventional next-token prediction. Its results are therefore not directly equivalent to the other four models.

## Dataset

**Dataset:** Bitext Customer Support LLM Chatbot Training Dataset

**Source:** `bitext/Bitext-customer-support-llm-chatbot-training-dataset`

The dataset contains customer-support examples with fields including:

- Instruction
- Response
- Category
- Intent

### Dataset preparation

- Original dataset: 26,872 records.
- Training, validation, and test split: 80%, 10%, and 10% approximately.
- Split performed using normalized instruction groups to reduce data leakage.
- Text normalization and tokenization applied.
- Vocabulary constructed using training data only.
- Statistical and neural language models trained using customer-support responses.

The dataset contains synthetic/template-generated examples. Its performance should not be assumed to represent real-world customer-support conversations.

**Dataset licensing:** CDLA-Sharing-1.0. Review the original dataset licence before redistributing dataset contents.

## Experimental Results

### Next-token prediction models

| Model | Top-1 Accuracy | Top-5 Accuracy | Perplexity |
|---|---:|---:|---:|
| Statistical N-gram (Stupid Backoff) | 64.13% | 88.90% | N/A |
| FFNN | 67.18% | 89.52% | 3.8932 |
| RNN | 67.15% | 89.57% | 3.5793 |
| LSTM | 69.56% | 91.49% | 3.1098 |

The statistical model uses Stupid Backoff for its prediction suggestions. Its scores are non-normalized ranking scores, so standard perplexity is not reported for this configuration.

A separate Bigram Add-k model with \(k=0.003\) achieved a test perplexity of **14.6196**.

### BERT masked-token prediction

| Metric | Fine-tuned BERT |
|---|---:|
| Test examples | 17,771 |
| Top-1 Accuracy | 87.43% |
| Top-5 Accuracy | 97.46% |
| Perplexity | 1.5554 |

BERT was evaluated on a fixed masked-token test set. One eligible token was masked in each selected sentence.

Its results should be interpreted separately from the next-token models because the prediction tasks and evaluation setups differ.

## Technology Stack

- **Language:** Python
- **Deep Learning:** PyTorch
- **Transformer Models:** Hugging Face Transformers
- **Text Processing:** NLTK
- **Data Processing:** Pandas, NumPy
- **Machine Learning Utilities:** Scikit-learn
- **Visualization:** Matplotlib
- **Interactive Interface:** Gradio

## Project Structure

```text
SupportReply-AI/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── bert_support_model/
│   ├── ffnn_best_model.pth
│   ├── rnn_best_model.pth
│   ├── lstm_best_model.pth
│   └── statistical_models.pkl
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_statistical_models.ipynb
│   └── 04_neural_models.ipynb
│
├── src/
│   ├── inference.py
│   ├── model_loader.py
│   ├── predictor.py
│   ├── preprocessing.py
│   └── dataset_exploration.py
│
├── results/
├── visualizations/
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Khubaib-Muhammad/SupportReply-AI.git
cd SupportReply-AI
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Verify model artifacts

The application requires its trained model files.

Ensure the following files are available:

- `models/statistical_models.pkl`
- `models/ffnn_best_model.pth`
- `models/rnn_best_model.pth`
- `models/lstm_best_model.pth`
- The fine-tuned BERT model and tokenizer in `models/bert_support_model/`

**Note:** The BERT model weights (`model.safetensors`) are approximately 418 MB and are excluded from Git. They must be obtained separately and placed in the expected directory before running the complete application.

### 5. Run the application

```powershell
python app/app.py
```

Open the local Gradio URL displayed in the terminal, normally:

```text
http://127.0.0.1:7860
```

## Application Features

- Interactive customer-support text input.
- Predictions from all five approaches.
- Top-5 prediction suggestions.
- Model-specific prediction scores.
- Inference time measurements.
- Prediction comparison visualizations.
- Evaluation metrics dashboard.
- Explanation of differences between next-token and masked-token prediction.

## Limitations

- The dataset is synthetic/template-generated and may not represent the diversity of real customer-support conversations.
- BERT performs masked-token prediction, unlike the other next-token models.
- The models predict tokens, not complete, verified customer-support responses.
- Inference times depend on hardware and runtime conditions.
- Prediction suggestions require human review and should not be treated as verified customer-support advice.

## Project Status

**Implementation and local application testing completed.**

The project includes dataset exploration, preprocessing, statistical modeling, neural model training, BERT fine-tuning, evaluation, and an interactive Gradio application.

## Disclaimer

SupportReply AI is an educational NLP research prototype developed for academic purposes. Its predictions are experimental suggestions and should not be used as authoritative customer-support advice without human review.