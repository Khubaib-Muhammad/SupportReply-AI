from threading import RLock

from src.model_loader import ModelLoader
from src.preprocessing import encode_context

from src.predictor import (
    StatisticalPredictor,
    NeuralPredictor,
    BERTPredictor
)


class SupportReplyInference:

    MODEL_NAMES = (
        "Statistical N-gram",
        "FFNN",
        "RNN",
        "LSTM",
        "BERT"
    )

    def __init__(self, eager_load=False):

        print("\nInitializing SupportReply AI inference engine...")

        self.loader = ModelLoader()

        self._statistical = None
        self._neural = None
        self._bert = None

        self._loading_lock = RLock()

        if eager_load:

            self.preload_models()

        print("SupportReply AI inference engine ready.")

        print(
            "Loading mode:",
            "Eager" if eager_load else "Lazy"
        )

    # ========================================================
    # LAZY STATISTICAL MODEL
    # ========================================================

    @property
    def statistical(self):

        with self._loading_lock:

            if self._statistical is None:

                print("\nLazy loading statistical model...")

                self.loader.load_statistical_models()

                self._statistical = StatisticalPredictor(
                    self.loader
                )

            return self._statistical

    # ========================================================
    # LAZY NEURAL MODELS
    # ========================================================

    @property
    def neural(self):

        with self._loading_lock:

            if self._neural is None:

                print("\nLazy loading neural models...")

                self.loader.load_neural_models()

                self._neural = NeuralPredictor(
                    self.loader
                )

            return self._neural

    # ========================================================
    # LAZY BERT MODEL
    # ========================================================

    @property
    def bert(self):

        with self._loading_lock:

            if self._bert is None:

                print("\nLazy loading BERT model...")

                self.loader.load_bert()

                self._bert = BERTPredictor(
                    self.loader
                )

            return self._bert

    # ========================================================
    # MODEL LOADING STATUS
    # ========================================================

    def get_loaded_models(self):

        with self._loading_lock:

            loaded = []

            if self._statistical is not None:

                loaded.append("Statistical N-gram")

            if self._neural is not None:

                loaded.extend([
                    "FFNN",
                    "RNN",
                    "LSTM"
                ])

            if self._bert is not None:

                loaded.append("BERT")

            return loaded

    # ========================================================
    # OPTIONAL EAGER LOADING
    # ========================================================

    def preload_models(self):

        _ = self.statistical
        _ = self.neural
        _ = self.bert

        return self.get_loaded_models()

    # ========================================================
    # PREDICTION PIPELINE
    # ========================================================

    def predict(
        self,
        text,
        top_k=5,
        selected_models=None
    ):

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                "Please enter a valid input sentence."
            )

        if not isinstance(top_k, int) or top_k < 1:

            raise ValueError(
                "top_k must be a positive integer."
            )

        if selected_models is None:

            selected_models = list(self.MODEL_NAMES)

        else:

            selected_models = list(selected_models)

        if not selected_models:

            raise ValueError(
                "Select at least one model."
            )

        invalid_models = [
            name
            for name in selected_models
            if name not in self.MODEL_NAMES
        ]

        if invalid_models:

            raise ValueError(
                f"Unknown models: {invalid_models}"
            )

        token_ids, tokens = encode_context(
            text,
            self.loader.word_to_idx,
            self.loader.context_length
        )

        results = {}

        # Statistical prediction
        if "Statistical N-gram" in selected_models:

            results["Statistical N-gram"] = (
                self.statistical.predict(
                    token_ids,
                    top_k
                )
            )

        # Neural predictions
        for model_name in ["FFNN", "RNN", "LSTM"]:

            if model_name in selected_models:

                results[model_name] = (
                    self.neural.predict_model(
                        model_name,
                        token_ids,
                        top_k
                    )
                )

        # BERT prediction
        if "BERT" in selected_models:

            results["BERT"] = self.bert.predict(
                text,
                top_k
            )

        return {
            "input_text": text,
            "input_tokens": tokens,
            "models": results
        }


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    engine = SupportReplyInference()

    sample_text = "i need help with my order"

    print("\nInitially loaded models:")

    print(engine.get_loaded_models())

    results = engine.predict(
        sample_text,
        top_k=5
    )

    print("\n" + "=" * 60)
    print("SUPPORTREPLY AI - PREDICTION RESULTS")
    print("=" * 60)

    print("\nInput:", results["input_text"])

    for model_name, result in results["models"].items():

        print("\n" + "-" * 50)
        print(model_name)
        print("-" * 50)

        print(
            "Inference time:",
            round(result["inference_time_ms"], 3),
            "ms"
        )

        print(
            "Prediction type:",
            result.get(
                "prediction_type",
                "next-token prediction"
            )
        )

        for index, prediction in enumerate(
            result["predictions"],
            start=1
        ):

            print(
                f"{index}. {prediction['token']} "
                f"| Score: {prediction['score']:.10g}"
            )

    print("\nLoaded models:")

    print(engine.get_loaded_models())