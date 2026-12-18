
from pathlib import Path
import json
import pickle

import torch
import torch.nn as nn

from transformers import AutoModelForMaskedLM, AutoTokenizer


# ============================================================
# FFNN ARCHITECTURE
# ============================================================

class FFNNLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        context_length=20,
        dropout=0.2,
        pad_idx=0,
        start_idx=2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_idx
        )

        self.fc1 = nn.Linear(
            context_length * embedding_dim,
            hidden_dim
        )

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        self.fc2 = nn.Linear(
            hidden_dim,
            vocab_size
        )

        self.pad_idx = pad_idx
        self.start_idx = start_idx

    def forward(self, x):

        embedded = self.embedding(x)

        flattened = embedded.reshape(
            embedded.size(0), -1
        )

        hidden = self.fc1(flattened)
        hidden = self.relu(hidden)
        hidden = self.dropout(hidden)

        logits = self.fc2(hidden)

        logits[:, self.pad_idx] = float("-inf")
        logits[:, self.start_idx] = float("-inf")

        return logits


# ============================================================
# RNN ARCHITECTURE
# ============================================================

class RNNLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        dropout=0.2,
        pad_idx=0,
        start_idx=2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_idx
        )

        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            nonlinearity="tanh"
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_dim,
            vocab_size
        )

        self.pad_idx = pad_idx
        self.start_idx = start_idx

    def forward(self, x):

        embedded = self.embedding(x)

        output, hidden = self.rnn(embedded)

        final_output = output[:, -1, :]
        final_output = self.dropout(final_output)

        logits = self.fc(final_output)

        logits[:, self.pad_idx] = float("-inf")
        logits[:, self.start_idx] = float("-inf")

        return logits


# ============================================================
# LSTM ARCHITECTURE
# ============================================================

class LSTMLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        dropout=0.2,
        pad_idx=0,
        start_idx=2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_idx
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_dim,
            vocab_size
        )

        self.pad_idx = pad_idx
        self.start_idx = start_idx

    def forward(self, x):

        embedded = self.embedding(x)

        output, (hidden, cell) = self.lstm(embedded)

        final_output = output[:, -1, :]
        final_output = self.dropout(final_output)

        logits = self.fc(final_output)

        logits[:, self.pad_idx] = float("-inf")
        logits[:, self.start_idx] = float("-inf")

        return logits


# ============================================================
# MODEL LOADER
# ============================================================

class ModelLoader:

    def __init__(self, project_root=None):

        self.root = Path(
            project_root or Path(__file__).resolve().parents[1]
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.context_length = 20

        # ----------------------------------------------------
        # LOAD VOCABULARY
        # ----------------------------------------------------

        vocab_path = (
            self.root / "data/processed/vocabulary.json"
        )

        with open(vocab_path, "r", encoding="utf-8") as file:
            self.word_to_idx = json.load(file)

        self.word_to_idx = {
            word: int(idx)
            for word, idx in self.word_to_idx.items()
        }

        self.idx_to_word = {
            idx: word
            for word, idx in self.word_to_idx.items()
        }

        self.vocab_size = len(self.word_to_idx)

        self.pad_idx = self.word_to_idx["<PAD>"]
        self.unk_idx = self.word_to_idx["<UNK>"]
        self.start_idx = self.word_to_idx["<s>"]
        self.end_idx = self.word_to_idx["</s>"]

        print("=" * 55)
        print("SUPPORTREPLY AI MODEL LOADER")
        print("=" * 55)

        print("Device:", self.device)
        print("Vocabulary size:", self.vocab_size)
        print("Context length:", self.context_length)

    # ========================================================
    # LOAD STATISTICAL MODELS
    # ========================================================

    def load_statistical_models(self):

        stats_path = (
            self.root / "models/statistical_models.pkl"
        )

        with open(stats_path, "rb") as file:
            self.statistical_models = pickle.load(file)

        print("\nSTATISTICAL MODELS LOADED")

        for key in [
            "unigram_counts",
            "bigram_counts",
            "trigram_counts",
            "fourgram_counts"
        ]:

            print(
                f"{key}: "
                f"{len(self.statistical_models[key]):,} entries"
            )

        self.statistical_configuration = (
            self.statistical_models.get(
                "model_configuration", {}
            )
        )

    # ========================================================
    # LOAD CHECKPOINT
    # ========================================================

    def _load_state_dict(self, path):

        return torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

    # ========================================================
    # LOAD NEURAL MODELS
    # ========================================================

    def load_neural_models(self):

        models_dir = self.root / "models"

        # FFNN
        self.ffnn = FFNNLanguageModel(
            vocab_size=self.vocab_size,
            pad_idx=self.pad_idx,
            start_idx=self.start_idx
        ).to(self.device)

        # RNN
        self.rnn = RNNLanguageModel(
            vocab_size=self.vocab_size,
            pad_idx=self.pad_idx,
            start_idx=self.start_idx
        ).to(self.device)

        # LSTM
        self.lstm = LSTMLanguageModel(
            vocab_size=self.vocab_size,
            pad_idx=self.pad_idx,
            start_idx=self.start_idx
        ).to(self.device)

        # Load saved weights
        self.ffnn.load_state_dict(
            self._load_state_dict(
                models_dir / "ffnn_best_model.pth"
            )
        )

        self.rnn.load_state_dict(
            self._load_state_dict(
                models_dir / "rnn_best_model.pth"
            )
        )

        self.lstm.load_state_dict(
            self._load_state_dict(
                models_dir / "lstm_best_model.pth"
            )
        )

        self.ffnn.eval()
        self.rnn.eval()
        self.lstm.eval()

        print("\nNEURAL MODELS LOADED")

        print("FFNN loaded successfully.")
        print("RNN loaded successfully.")
        print("LSTM loaded successfully.")

    # ========================================================
    # LOAD BERT FROM HUGGING FACE
    # ========================================================

    def load_bert(self):

        bert_repo = "khubaib1111/supportreply-bert"
        bert_revision = "c6926e41c5636effd08a9c1462a46ade49a93e36"

        print("\nLoading BERT from Hugging Face...")
        print("Repository:", bert_repo)
        print("Revision:", bert_revision)

        self.bert_tokenizer = AutoTokenizer.from_pretrained(
            bert_repo,
            revision=bert_revision,
            token=False
        )

        self.bert = AutoModelForMaskedLM.from_pretrained(
            bert_repo,
            revision=bert_revision,
            token=False
        ).to(self.device)

        self.bert.eval()

        print("\nBERT LOADED")
        print("BERT tokenizer loaded successfully.")
        print("BERT model loaded successfully.")

    # ========================================================
    # LOAD EVERYTHING
    # ========================================================

    def load_all(self):

        print("\nLoading all project models...")

        self.load_statistical_models()
        self.load_neural_models()
        self.load_bert()

        print("\n" + "=" * 55)
        print("ALL FIVE MODEL APPROACHES LOADED SUCCESSFULLY")
        print("=" * 55)
