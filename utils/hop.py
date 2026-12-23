import argparse
import os

import spacy
from transformers import GPT2Tokenizer, AddedToken
from tqdm import tqdm

from utils.utils import load_sentences_from_file, save_dataset

SINGULAR_MARKER = '🅂'
PLURAL_MARKER = '🄿'


def tokenizer_with_markers():
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    marker_list = [SINGULAR_MARKER, PLURAL_MARKER]
    if len(marker_list) == 0:
        return tokenizer

    new_tokens = []
    for marker in marker_list:
        new_tokens.append(AddedToken(marker, lstrip=True, rstrip=False))
    tokenizer.add_tokens(new_tokens)
    return tokenizer


nlp = spacy.load("en_core_web_trf")
tokenizer = tokenizer_with_markers()


def wordhop(text: str) -> str:
    doc = nlp(text)
    tokens = list(doc)
    result = []
    pending_markers = []  # List of (target_word_count, marker) tuples
    word_count = 0

    for i, token in enumerate(tokens):
        # Check if we should insert any pending markers at this word count
        markers_to_insert = [m for wc, m in pending_markers if wc == word_count]
        for marker in markers_to_insert:
            result.append(marker)
            result.append(' ')
        # Remove inserted markers
        pending_markers = [(wc, m) for wc, m in pending_markers if wc != word_count]

        if is_3rd_person_present_verb(token):
            # Use spaCy's lemma
            result.append(' ' + token.lemma_)
            # Schedule marker to be inserted 4 words after this verb
            marker = SINGULAR_MARKER if is_singular_verb(token) else PLURAL_MARKER
            target_wc = word_count + 4 + (1 if not token.is_punct else 0)
            pending_markers.append((target_wc, ' ' + marker))
        else:
            result.append(token.text)

        # Increment word count (skip punctuation)
        if not token.is_punct:
            word_count += 1

        # Preserve spacing
        if token.whitespace_:
            result.append(' ')

    # Add any remaining markers at the end
    for _, marker in pending_markers:
        result.append(' ')
        result.append(marker)

    return ''.join(result).strip().replace('  ', ' ')


def is_3rd_person_present_verb(token) -> bool:
    if token.tag_ in ['VBZ', 'VBP']:
        return True
    if token.pos_ == 'VERB':
        morph = token.morph.to_dict()
        if morph.get('Tense') == 'Pres' and morph.get('VerbForm') == 'Fin':
            return True
    return False


def is_singular_verb(token) -> bool:
    if token.tag_ == 'VBZ':
        return True
    morph = token.morph.to_dict()
    if morph.get('Number') == 'Sing' and morph.get('Person') == '3':
        return True
    return False


def pre_process(input_file, training_data_path):
    training_data = []
    sentences = load_sentences_from_file(input_file)
    for sentence in tqdm(sentences):
        training_data.append((wordhop(sentence), sentence))
    save_dataset(training_data, training_data_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', type=str, required=True)

    args = parser.parse_args()

    pre_process(args.input, f"training_data_{os.path.basename(args.input).split('.')[0]}_wordHop.json")
