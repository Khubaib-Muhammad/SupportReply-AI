# SupportReply AI

[![Open the Streamlit demo](https://img.shields.io/badge/Streamlit-Live%20demo-FF4B4B?logo=streamlit&logoColor=white)](https://supportreply-ai.streamlit.app/)
[![Fine-tuned BERT on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Fine--tuned%20BERT-FFD21E)](https://huggingface.co/khubaib1111/supportreply-bert)
[![PyTorch CPU inference](https://img.shields.io/badge/PyTorch-CPU%20inference-EE4C2C?logo=pytorch&logoColor=white)](app/requirements.txt)
[![Read the project report](https://img.shields.io/badge/Project%20report-PDF-2563EB)](report/SupportReply-AI-Polished-Report.pdf)

What comes after **“I need help with my order”**? In the live demo, the N-gram model and LSTM suggested **number**, the feedforward network and BERT suggested **details**, and the RNN suggested **and**.

SupportReply AI lets you compare five language models on the same customer-support text. It shows ranked suggestions, the score behind each suggestion and the time each model took. Four models predict the next token. BERT fills a masked position, so its evaluation is reported separately.

**[Try the demo](https://supportreply-ai.streamlit.app/)** · [Run locally](#run-locally) · [Test results](#test-results) · [CPU benchmarks](#cpu-benchmarks) · [Deployment](#deploy-on-streamlit-community-cloud)

[![SupportReply AI showing the top suggestion from each model and the inference time for the order example](docs/images/model-comparison.jpg)](https://supportreply-ai.streamlit.app/)

*One request on Streamlit Community Cloud. The times in the screenshot vary with the host, input and model loading state.*

## Try a prediction

1. Open the [demo](https://supportreply-ai.streamlit.app/) and select **Live Predictions** in the sidebar. Start with the order example or enter up to 300 characters of fictional support text.
2. Keep the four default models or add **BERT** under **Select Models**. Choose 1–10 suggestions per model and click **Generate Predictions**.
3. Compare the first choices, inspect the ranked tokens and select **Download Predictions CSV** to save the results.

Try `i would like to request a` next. In a local test, all four next-token models suggested `refund`. BERT suggested `compensation`. Both fit the sentence, but only an exact match with the recorded target earns top-1 credit.

<details>
<summary>View the input form with all five models selected</summary>

![Live Token Predictions with the order example, five selected models and five suggestions per model](docs/images/live-predictions.jpg)

</details>

The dashboard also includes **Model Comparison**, **Dataset Analysis**, **Model Architecture** and **About Project**, where you can download the report.

## Run locally

The Streamlit app runs on CPU using the saved models. The commands below use Windows PowerShell and Python 3.14, matching the clean installation tested with Python 3.14.2.

```powershell
git clone https://github.com/Khubaib-Muhammad/SupportReply-AI.git
Set-Location SupportReply-AI
py -3.14 -m venv venv
.\venv\Scripts\python.exe -m pip install -r app/requirements.txt
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open the local URL printed in the terminal, usually [localhost:8501](http://localhost:8501). Run commands from the repository root.

- **Included in Git** — the [word vocabulary](data/processed/vocabulary.json), statistical counts and [FFNN, RNN and LSTM checkpoints](models/).
- **Fetched on first BERT use** — the [fine-tuned model and tokenizer](https://huggingface.co/khubaib1111/supportreply-bert) at revision `c6926e41c5636effd08a9c1462a46ade49a93e36`. The [loader](src/model_loader.py) accesses the public repository without a token. The first download requires internet access.

<details>
<summary>Run a prediction directly in Python</summary>

From the repository root, run this example with the same environment. Pass model names explicitly to limit inference. Omitting `selected_models` runs all five models, including BERT.

```python
from src.runtime import configure_cpu_runtime

configure_cpu_runtime()

from src.inference import SupportReplyInference

engine = SupportReplyInference()
result = engine.predict(
    "i need help with my order",
    top_k=5,
    selected_models=["Statistical N-gram", "LSTM"],
)

for name, output in result["models"].items():
    tokens = [item["token"] for item in output["predictions"]]
    print(name, tokens)
```

The [inference engine](src/inference.py) loads statistical counts, neural checkpoints and BERT independently on demand. Choosing LSTM loads the three neural checkpoints but runs only LSTM. You can inspect the [tokenizer](src/preprocessing.py) and [model-specific scoring code](src/predictor.py) to see how each suggestion is ranked.

</details>

<details>
<summary>Use the original Gradio interface or run notebooks</summary>

The [root requirements](requirements.txt) include Gradio, Jupyter and the training and analysis packages. The following commands create a separate development environment next to the repository.

```powershell
py -3.14 -m venv ..\SupportReply-AI-dev
..\SupportReply-AI-dev\Scripts\python.exe -m pip install -r requirements.txt
..\SupportReply-AI-dev\Scripts\python.exe app/app.py
```

For the experiments, start Jupyter with `..\SupportReply-AI-dev\Scripts\python.exe -m jupyter notebook` and open [notebooks](notebooks/). The four notebooks cover dataset exploration, preprocessing, statistical models and neural models. See the [report](report/SupportReply-AI-Polished-Report.pdf) for the BERT fine-tuning protocol.

</details>

## Test results

**Top-1** measures how often the first suggestion matches the target. **Top-5** measures how often the target appears among the first five suggestions. Lower perplexity indicates that a model assigned higher probability to the observed tokens on average.

### Next-token prediction

| Model | Top-1 | Top-5 | Perplexity |
| --- | ---: | ---: | ---: |
| Statistical N-gram with Stupid Backoff | 64.13% | 88.90% | — |
| Feedforward neural network (FFNN) | 67.18% | 89.52% | 3.8932 |
| Recurrent neural network (RNN) | 67.15% | 89.57% | 3.5793 |
| **Long short-term memory (LSTM)** | **69.56%** | **91.49%** | **3.1098** |

LSTM had the highest next-token top-1 accuracy, **2.38 percentage points** ahead of FFNN. Stupid Backoff produces unnormalized ranking scores, so standard perplexity does not apply. A separate Add-k bigram experiment achieved **14.6196** test perplexity with `k = 0.003`.

[Experiment results](results/master_experiment_results.json) · [Neural results](results/neural_models_results.json) · [Accuracy chart](visualizations/03_neural_accuracy.png)

### Masked-token prediction

Both BERT checkpoints were evaluated on the same **17,771** examples. Each example masked one alphabetic token represented by a single WordPiece. BERT could use the surrounding sentence, including words after the mask.

| BERT checkpoint | Top-1 | Top-5 | Perplexity on masked targets |
| --- | ---: | ---: | ---: |
| Pretrained `bert-base-uncased` | 57.82% | 79.02% | 7.5985 |
| **Fine-tuned on support text** | **87.43%** | **97.46%** | **1.5554** |

Fine-tuning improved masked-token top-1 accuracy by **29.61 percentage points**. In the demo, BERT fills a mask appended to the user's text before a period. The held-out evaluation uses masks within sentences, so 87.43% does not estimate the accuracy of live completions.

[BERT evaluation](results/bert_evaluation_results.json) · [Before and after fine-tuning](visualizations/05_bert_top1_accuracy.png)

## Dataset and training

The [Bitext Customer Support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) contains **26,872 records** across **11 categories** and **27 intents**. The models learn from support responses. Customer instructions determine how records are grouped for splitting.

| Training | Validation | Test | Split method |
| ---: | ---: | ---: | --- |
| 21,546 | 2,657 | 2,669 | `GroupShuffleSplit` by normalized instruction, seed 42 |

Identical normalized instructions stayed in the same split. Similar response templates can still appear across splits. The dataset card lists CDLA-Sharing-1.0 for the source data.

| Model family | Training and inference choices |
| --- | --- |
| Statistical | Count 1–4-grams. For each candidate, use the longest observed context and discount each fallback by 0.4. |
| FFNN, RNN and LSTM | Use a training-only vocabulary of 3,910 entries shared with the statistical model. Left-pad or trim the input to 20 tokens. Train with 128-dimensional embeddings, 256 hidden units, dropout of 0.2 and AdamW. |
| BERT | Fine-tune `bert-base-uncased` for three epochs with 15% dynamic masking, a 128-token limit, batch size 32 and learning rate `2e-5`. Left truncation during inference preserves the final mask. |

[Split metadata](data/processed/split_metadata.json) · [Dataset overview](visualizations/13_dataset_overview.png) · [All charts](visualizations/)

## CPU benchmarks

Optimizing N-gram scoring cut mean five-model request time by **67.67%** on the development CPU. Each row below describes a separate Windows experiment.

| Experiment | Observed result | What changed |
| --- | --- | --- |
| [Five-model baseline](results/deployment/baseline_cpu_benchmark.json) and [optimized run](results/deployment/optimized_statistical_cpu_benchmark.json) | Mean request time fell from **227.09 to 73.42 ms** (3.09× speedup) | Precomputed repeated work in the statistical predictor. Both runs used the same five prompts with all models loaded and no warm-up requests. |
| [N-gram predictor](results/deployment/statistical_optimization_results.json) | **262.42 to 13.99 ms** mean (18.76× speedup) | The optimized version matched the baseline in all 168 checks across 56 inputs and three values of k. |
| [Candidate index removal](results/deployment/statistical_index_memory_results.json) | Estimated **73.06 MiB** saved | A [coverage audit](results/deployment/statistical_memory_audit.json) found every higher-order candidate in the unigram vocabulary. Reusing that vocabulary removed three redundant indexes. |
| [Thread settings](results/deployment/cpu_thread_benchmark.json) | **64.58 ms** mean at 3 intra-op and 1 inter-op thread | This combination was fastest among five configurations on the test CPU. The [runtime](src/runtime.py) defaults to at most three intra-op threads and one inter-op thread on CPU. |
| [BERT quantization](results/deployment/bert_quantization_results.json) | INT8 reduced serialized size from **417.83 to 173.19 MiB** but raised mean latency from **52.95 to 91.60 ms** | INT8 agreed with FP32 on the first suggestion for 11 of 20 prompts. The deployed app retains FP32. |

The five-model benchmark excludes initialization and browser rendering. The memory estimate uses sampled resident memory from separate runs.

**Cold starts matter.** In a separate local check with lazy loading, the first five-model request took 6.76 seconds. The next four averaged 75.49 ms. Cloud response times also depend on caching and concurrent use.

<details>
<summary>Reproduce the reliability checks and benchmarks</summary>

Use a full Git clone. The statistical test reads the original predictor from commit `86d3916`. The benchmark scripts also need `psutil`. These commands write results to [results/deployment](results/deployment/), so review the Git diff afterward.

```powershell
.\venv\Scripts\python.exe -m pip install psutil
.\venv\Scripts\python.exe tests/test_statistical_optimization.py
.\venv\Scripts\python.exe tests/test_bert_reliability.py
.\venv\Scripts\python.exe scripts/benchmark_cpu_threads.py
.\venv\Scripts\python.exe scripts/benchmark_bert_quantization.py
```

The [BERT reliability check](results/deployment/bert_reliability_results.json) preserved all ten short-input results and recovered the appended mask on all five long inputs. The quantization script is an experiment that uses a deprecated PyTorch API. It is separate from the Streamlit startup path.

</details>

## Deploy on Streamlit Community Cloud

From [Community Cloud](https://share.streamlit.io/), create an app from the GitHub repository. Use the following settings for this project.

| Setting | Value |
| --- | --- |
| Repository | `Khubaib-Muhammad/SupportReply-AI` or your fork |
| Branch | `main` |
| Entry point | [app/streamlit_app.py](app/streamlit_app.py) |
| Python | 3.14 for the tested environment |
| App dependencies | [app/requirements.txt](app/requirements.txt) |
| Theme and server settings | [.streamlit/config.toml](.streamlit/config.toml) |

[Community Cloud checks the entry point directory first](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies). The app uses the CPU build of PyTorch, Transformers, Hugging Face Hub, Streamlit, pandas and NumPy. Streamlit caches the inference engine across reruns. Leaving BERT unselected lets visitors try the other four models before the server downloads the largest checkpoint.

After deployment, run the order example with five suggestions per model. The four defaults should return **20 suggestions**. Add BERT and repeat to get **25 suggestions**, then try the CSV export.

## Scope and limitations

SupportReply AI is an educational NLP project. It suggests individual tokens and cannot verify order status, company policies or refund eligibility. Template-based training data can produce repeated phrases and placeholders. The dashboard filters some tokens for readability, so its visible rankings can differ from the offline evaluation. Use fictional examples in the public demo and review suggestions before using them in customer communication.
