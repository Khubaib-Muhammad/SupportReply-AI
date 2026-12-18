
import time

import torch
import torch.nn.functional as F


class StatisticalPredictor:
    def __init__(self, model_loader):
        self.idx_to_word = model_loader.idx_to_word
        self.word_to_idx = model_loader.word_to_idx

        self.pad_idx = model_loader.pad_idx
        self.unk_idx = model_loader.unk_idx
        self.start_idx = model_loader.start_idx
        self.end_idx = model_loader.end_idx

        statistical = model_loader.statistical_models
        configuration = model_loader.statistical_configuration

        self.unigram_counts = statistical["unigram_counts"]
        self.bigram_counts = statistical["bigram_counts"]
        self.trigram_counts = statistical["trigram_counts"]
        self.fourgram_counts = statistical["fourgram_counts"]

        self.bigram_context_counts = statistical["bigram_context_counts"]
        self.trigram_context_counts = statistical["trigram_context_counts"]
        self.fourgram_context_counts = statistical["fourgram_context_counts"]

        self.alpha = configuration.get("stupid_backoff_alpha", 0.4)

        # Precompute constant values for faster inference.
        self.total_unigrams = sum(self.unigram_counts.values())

        self.excluded_token_ids = {
            self.pad_idx,
            self.unk_idx,
            self.start_idx,
            self.end_idx
        }

        self.valid_tokens = {
            token_id: token
            for token_id, token in self.idx_to_word.items()
            if token_id not in self.excluded_token_ids
            and any(char.isalnum() for char in token)
        }

        self.unigram_fallback_scores = {
            token_id: (
                self.alpha ** 3
                * count
                / self.total_unigrams
            )
            for token_id, count in self.unigram_counts.items()
        } if self.total_unigrams else {}

        # Build indexes for faster candidate retrieval.
        self.bigram_candidates = {}
        self.trigram_candidates = {}
        self.fourgram_candidates = {}

        for (context, token_id), count in self.bigram_counts.items():
            self.bigram_candidates.setdefault(context, []).append(
                (token_id, count)
            )

        for (context, token_id), count in self.trigram_counts.items():
            self.trigram_candidates.setdefault(context, []).append(
                (token_id, count)
            )

        for (context, token_id), count in self.fourgram_counts.items():
            self.fourgram_candidates.setdefault(context, []).append(
                (token_id, count)
            )

        print("Statistical predictor initialized successfully.")

    def predict(self, token_ids, top_k=5):
        start_time = time.perf_counter()

        context = tuple(token_ids[-3:])

        candidates = set()

        # Collect candidates from available n-gram contexts.
        if len(context) >= 3:
            candidates.update(
                token_id
                for token_id, _ in self.fourgram_candidates.get(
                    context, []
                )
            )

        if len(context) >= 2:
            candidates.update(
                token_id
                for token_id, _ in self.trigram_candidates.get(
                    context[-2:], []
                )
            )

        if len(context) >= 1:
            candidates.update(
                token_id
                for token_id, _ in self.bigram_candidates.get(
                    context[-1], []
                )
            )

        # Include unigram candidates as the final fallback.
        candidates.update(self.unigram_counts.keys())

        predictions = []

        for candidate in candidates:

            if candidate in self.excluded_token_ids:
                continue

            token = self.valid_tokens.get(candidate)

            if token is None:
                # Preserve original handling of unmapped IDs.
                if candidate not in self.idx_to_word:
                    token = "<UNK>"
                else:
                    continue

            score = 0.0

            # Fourgram score.
            if len(context) >= 3:
                fourgram_key = (context, candidate)

                if fourgram_key in self.fourgram_counts:
                    denominator = self.fourgram_context_counts.get(
                        context, 0
                    )

                    if denominator:
                        score = (
                            self.fourgram_counts[fourgram_key]
                            / denominator
                        )

            # Trigram fallback.
            if score == 0.0 and len(context) >= 2:
                trigram_context = context[-2:]
                trigram_key = (trigram_context, candidate)

                if trigram_key in self.trigram_counts:
                    denominator = self.trigram_context_counts.get(
                        trigram_context, 0
                    )

                    if denominator:
                        score = (
                            self.alpha
                            * self.trigram_counts[trigram_key]
                            / denominator
                        )

            # Bigram fallback.
            if score == 0.0 and len(context) >= 1:
                bigram_context = context[-1]
                bigram_key = (bigram_context, candidate)

                if bigram_key in self.bigram_counts:
                    denominator = self.bigram_context_counts.get(
                        bigram_context, 0
                    )

                    if denominator:
                        score = (
                            self.alpha ** 2
                            * self.bigram_counts[bigram_key]
                            / denominator
                        )

            # Unigram fallback.
            if score == 0.0:
                score = self.unigram_fallback_scores.get(
                    candidate, 0.0
                )

            if score > 0:
                predictions.append({
                    "token_id": candidate,
                    "token": token,
                    "score": score,
                    "score_type": "stupid_backoff_score"
                })

        predictions.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "model": "Statistical N-gram",
            "predictions": predictions[:top_k],
            "inference_time_ms": inference_time
        }


class NeuralPredictor:
    def __init__(self, model_loader):
        self.device = model_loader.device
        self.idx_to_word = model_loader.idx_to_word

        self.pad_idx = model_loader.pad_idx
        self.unk_idx = model_loader.unk_idx
        self.start_idx = model_loader.start_idx
        self.end_idx = model_loader.end_idx

        self.context_length = model_loader.context_length

        self.models = {
            "FFNN": model_loader.ffnn,
            "RNN": model_loader.rnn,
            "LSTM": model_loader.lstm
        }

        for model in self.models.values():
            model.eval()

        print("Neural predictor initialized successfully.")

    def predict_model(self, model_name, token_ids, top_k=5):

        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")

        model = self.models[model_name]

        # Keep only the most recent context tokens.
        token_ids = token_ids[-self.context_length:]

        # Apply left padding.
        token_ids = (
            [self.pad_idx] * (
                self.context_length - len(token_ids)
            )
            + token_ids
        )

        input_tensor = torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=self.device
        )

        start_time = time.perf_counter()

        with torch.inference_mode():

            logits = model(input_tensor)

            # Prevent special tokens from being suggested.
            logits[:, self.pad_idx] = float("-inf")
            logits[:, self.start_idx] = float("-inf")
            logits[:, self.unk_idx] = float("-inf")
            logits[:, self.end_idx] = float("-inf")

            probabilities = F.softmax(logits, dim=-1)

            # Retrieve extra candidates because some may be filtered.
            candidate_count = min(
                probabilities.shape[-1],
                top_k * 10
            )

            top_probabilities, top_indices = torch.topk(
                probabilities,
                k=candidate_count,
                dim=-1
            )

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        predictions = []

        for token_id, probability in zip(
            top_indices[0].tolist(),
            top_probabilities[0].tolist()
        ):

            token = self.idx_to_word.get(
                token_id, "<UNK>"
            )

            if token in {
                "<PAD>",
                "<UNK>",
                "<s>",
                "</s>"
            }:
                continue

            # Exclude standalone punctuation.
            if not any(char.isalnum() for char in token):
                continue

            predictions.append({
                "token_id": token_id,
                "token": token,
                "score": probability,
                "score_type": "softmax_probability"
            })

            if len(predictions) >= top_k:
                break

        return {
            "model": model_name,
            "predictions": predictions,
            "inference_time_ms": inference_time
        }

    def predict_all(self, token_ids, top_k=5):

        return {
            name: self.predict_model(
                name,
                token_ids,
                top_k
            )
            for name in self.models
        }

class BERTPredictor:
    def __init__(self, model_loader):
        self.device = model_loader.device
        self.model = model_loader.bert
        self.tokenizer = model_loader.bert_tokenizer

        # Preserve the appended prediction mask for long inputs.
        self.tokenizer.truncation_side = "left"

        self.model.eval()

        self.mask_token = self.tokenizer.mask_token
        self.mask_token_id = self.tokenizer.mask_token_id

        print("BERT predictor initialized successfully.")

    def predict(self, text, top_k=5):
        start_time = time.perf_counter()

        # Add a mask at the end of the input.
        clean_text = text.strip().rstrip(".,!?;:")

        masked_text = clean_text + " " + self.mask_token + " ."

        inputs = self.tokenizer(
            masked_text,
            return_tensors="pt",
            truncation=True,
            max_length=128
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        mask_positions = (
            inputs["input_ids"][0] == self.mask_token_id
        ).nonzero(as_tuple=True)[0]

        if len(mask_positions) == 0:
            raise ValueError("BERT mask token was not found.")

        mask_position = mask_positions[-1].item()

        with torch.inference_mode():
            outputs = self.model(**inputs)

            logits = outputs.logits[0, mask_position]

            probabilities = F.softmax(logits, dim=-1)

            top_probabilities, top_indices = torch.topk(
                    probabilities,
                    k=min(top_k * 50, probabilities.shape[-1])
                    )
        predictions = []
        seen_tokens = set()

        for token_id, probability in zip(
            top_indices.tolist(),
            top_probabilities.tolist()
        ):
            token = self.tokenizer.convert_ids_to_tokens(
                token_id
            )

            # Ignore special tokens.
            if token in self.tokenizer.all_special_tokens:
                continue

            # Ignore WordPiece continuation fragments.
            if token.startswith("##"):
                continue

            if not any(char.isalnum() for char in token):
                continue

            if token.lower() in seen_tokens:
                continue

            seen_tokens.add(token.lower())

            predictions.append({
                "token_id": token_id,
                "token": token,
                "score": probability,
                "score_type": "masked_token_probability"
            })

            if len(predictions) >= top_k:
                break

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "model": "BERT",
            "predictions": predictions,
            "inference_time_ms": inference_time,
            "prediction_type": "masked_token_prediction"
        }
