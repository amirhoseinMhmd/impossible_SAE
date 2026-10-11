import argparse
import os
import random
from typing import List

from transformers import GPT2Tokenizer
from tqdm import tqdm

from utils.utils import load_sentences_from_file, save_dataset

tokenizer = None


def _init_tokenizer():
    global tokenizer
    if tokenizer is None:
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token


_init_tokenizer()

REVERSE_MARKER = '🅁'


def noreverse(text: str) -> str:
    text = text.strip()
    token_ids = tokenizer.encode(text)
    tokens = [tokenizer.decode([tid]) for tid in token_ids]

    if len(tokens) == 0:
        return text

    # Insert 🅁 at a random position
    insert_pos = random.randint(1, len(tokens))
    tokens.insert(insert_pos, ' ' + REVERSE_MARKER)

    return ''.join(tokens)


def partial_reverse(text: str) -> str:
    random.seed(42)
    text = text.strip()
    token_ids = tokenizer.encode(text)
    tokens = [tokenizer.decode([tid]) for tid in token_ids]

    if len(tokens) < 3:
        return None

    # Insert 🅁 at a random position
    insert_pos = random.randint(0, len(tokens) - 2)

    # Split tokens
    before = tokens[:insert_pos]
    after = tokens[insert_pos:]

    # Reverse the tokens after 🅁
    after_reversed = after[::-1]

    result = before + [REVERSE_MARKER] + after_reversed

    return ' '.join(result).replace('  ', ' ')


def partial_reverse_joined(text: str) -> str:
    """Same perturbation as partial_reverse (same seed, marker position and token order), but the
    decoded tokens are joined back into text instead of being separated by spaces. Each decoded
    GPT-2 token already carries its own leading space, so ' '.join gives every token an extra one
    and re-tokenization turns e.g. ',' into ' ,'. Used only as the observer's view of the
    Perturbed text; the recovery models were trained and run on the space-separated form."""
    random.seed(42)
    text = text.strip()
    token_ids = tokenizer.encode(text)
    tokens = [tokenizer.decode([tid]) for tid in token_ids]

    if len(tokens) < 3:
        return None

    insert_pos = random.randint(0, len(tokens) - 2)
    before = tokens[:insert_pos]
    after_reversed = tokens[insert_pos:][::-1]

    # ' ' + marker keeps the marker a separate pre-token, so its byte tokens never merge with
    # neighbouring punctuation and the pooling mask (keep_mask.py) still matches it
    return ''.join(before) + ' ' + REVERSE_MARKER + ''.join(after_reversed)


def full_reverse(text: str) -> str:
    text = text.strip()
    token_ids = tokenizer.encode(text)
    tokens = [tokenizer.decode([tid]) for tid in token_ids]

    if len(tokens) == 0:
        return text

    # Insert 🅁 at a random position
    insert_pos = random.randint(0, len(tokens))
    tokens.insert(insert_pos, ' ' + REVERSE_MARKER)

    # Reverse all tokens
    tokens_reversed = tokens[::-1]

    return ' '.join(tokens_reversed).replace('  ', ' ')


def partial_reverse_batch(texts: List[str]) -> List[tuple]:
    training_data = []
    for sentence in tqdm(texts):
        training_data.append((partial_reverse(sentence), sentence))
    return training_data

def pre_process(input_file, training_data_path):
    training_data = []
    sentences = load_sentences_from_file(input_file)
    for sentence in tqdm(sentences):
        training_data.append((partial_reverse(sentence), sentence))
    save_dataset(training_data, training_data_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', type=str, required=True, )

    args = parser.parse_args()

    pre_process(args.input, f"training_data_{os.path.basename(args.input).split('.')[0]}_partialReverse.json")
