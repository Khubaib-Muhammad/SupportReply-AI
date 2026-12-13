
import re


def tokenize_text(text):
    """
    Tokenize text using the same basic regex approach
    used during the original project preprocessing.
    """

    text = text.lower().strip()

    tokens = re.findall(
        r"\w+(?:['’]\w+)*|[^\w\s]",
        text,
        flags=re.UNICODE
    )

    return tokens


def encode_context(text, word_to_idx, context_length=20):
    """
    Convert text into a left-padded context of token IDs.
    """

    tokens = tokenize_text(text)

    encoded = [
        word_to_idx.get(token, word_to_idx["<UNK>"])
        for token in tokens
    ]

    encoded = encoded[-context_length:]

    padding_length = context_length - len(encoded)

    encoded = (
        [word_to_idx["<PAD>"]] * padding_length
        + encoded
    )

    return encoded, tokens
