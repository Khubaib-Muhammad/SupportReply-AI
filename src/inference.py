
from src.model_loader import ModelLoader
from src.preprocessing import encode_context
from src.predictor import (
    StatisticalPredictor,
    NeuralPredictor,
    BERTPredictor
)


class SupportReplyInference:

    def __init__(self):

        print("\nInitializing SupportReply AI inference engine...")

        # Load all five trained model approaches.
        self.loader = ModelLoader()
        self.loader.load_all()

        # Initialize predictors.
        self.statistical = StatisticalPredictor(self.loader)
        self.neural = NeuralPredictor(self.loader)
        self.bert = BERTPredictor(self.loader)

        print("\nSupportReply AI inference engine ready.")

    def predict(self, text, top_k=5):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Please enter a valid input sentence.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        # Convert input text into the word-level vocabulary.
        token_ids, tokens = encode_context(
            text,
            self.loader.word_to_idx,
            self.loader.context_length
        )

        # Run the statistical model.
        statistical_result = self.statistical.predict(
            token_ids,
            top_k
        )

        # Run FFNN, RNN, and LSTM.
        neural_results = self.neural.predict_all(
            token_ids,
            top_k
        )

        # Run BERT separately because it uses masked-token prediction.
        bert_result = self.bert.predict(
            text,
            top_k
        )

        return {
            "input_text": text,
            "input_tokens": tokens,
            "models": {
                "Statistical N-gram": statistical_result,
                "FFNN": neural_results["FFNN"],
                "RNN": neural_results["RNN"],
                "LSTM": neural_results["LSTM"],
                "BERT": bert_result
            }
        }


if __name__ == "__main__":

    engine = SupportReplyInference()

    sample_text = "i need help with my order"

    results = engine.predict(sample_text, top_k=5)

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

        print("Prediction type:", result.get(
            "prediction_type",
            "next-token prediction"
        ))

        for index, prediction in enumerate(
            result["predictions"],
            start=1
        ):
            print(
                f"{index}. {prediction['token']} "
                f"| Score: {prediction['score']:.10g}"
            )
