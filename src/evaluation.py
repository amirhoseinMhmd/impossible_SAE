import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import GPT2Tokenizer, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.exact_match import exact_match
from evaluation.bleu import bleu_score
from utils.utils import load_sentences_from_file, save_dataset, get_device
from utils.reverse import partial_reverse_batch
from utils.hop import wordhop_batch
from utils.shuffle import local_shuffle_batch, local_shuffle_batch_with_window, full_shuffle_batch

metrics = {
    'exact_match': exact_match,
    'BLEU': bleu_score
}

functions = {
    "partialReverse": partial_reverse_batch,
    "localShuffle": local_shuffle_batch,
    "localShuffle3": lambda texts: local_shuffle_batch_with_window(texts, window_size=3),
    "localShuffle5": lambda texts: local_shuffle_batch_with_window(texts, window_size=5),
    "fullShuffle": lambda texts: full_shuffle_batch(texts, seed=57),
    "wordHop": wordhop_batch
}

DEVICE = get_device()


def load_test_data(dataset_path):
    if not Path(dataset_path).exists():
        raise FileNotFoundError(f"Test data file not found: {dataset_path}")

    lines = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)

    return lines


def generate_test_data(input_file, type_of_perturbation):
    print("Generating training data...")
    sentences = load_sentences_from_file(input_file)
    training_data = functions[type_of_perturbation](sentences)
    return training_data


def split_into_chunks(text, tokenizer, max_chunk_size=800, overlap=100):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks = []

    if len(tokens) <= max_chunk_size:
        return [{'text': text, 'start': 0, 'end': len(tokens)}]

    start = 0
    while start < len(tokens):
        end = min(start + max_chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append({'text': chunk_text, 'start': start, 'end': end})

        if end >= len(tokens):
            break
        start = end - overlap

    return chunks


def merge_chunks(chunks, overlap, tokenizer):
    if len(chunks) <= 1:
        return chunks[0] if chunks else ""

    result = chunks[0]
    for i in range(1, len(chunks)):
        result = result.rstrip() + " " + chunks[i].lstrip()

    return result


def process_single_chunk(input_text, tokenizer, model, max_position_embeddings):
    prompt = f"Fix this text: {input_text}\nCorrected:"

    prompt_encoding = tokenizer(prompt, return_tensors="pt")
    input_ids = prompt_encoding['input_ids'].to(DEVICE)
    attention_mask = prompt_encoding['attention_mask'].to(DEVICE)

    input_tokens = tokenizer.encode(input_text)
    input_length = prompt_encoding['input_ids'].shape[1]

    max_new_tokens = min(len(input_tokens) + 5, max_position_embeddings - input_length)
    min_new_tokens = max(1, len(input_tokens) - 5)

    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            temperature=0.3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(output[0], skip_special_tokens=True)

    if "Corrected:" in generated:
        corrected = generated.split("Corrected:")[1].strip()
    else:
        corrected = generated

    return corrected


def process_long_text(input_corrupted, tokenizer, model, max_position_embeddings):
    input_tokens = tokenizer.encode(input_corrupted)
    prompt_template = "Fix this text: {}\nCorrected:"

    prompt_overhead = len(tokenizer.encode(prompt_template.format("")))
    max_input_size = max_position_embeddings - prompt_overhead - 50

    if len(input_tokens) <= max_input_size:
        return process_single_chunk(input_corrupted, tokenizer, model, max_position_embeddings)

    print(f"\n  Text too long ({len(input_tokens)} tokens), splitting into chunks...")
    chunks = split_into_chunks(input_corrupted, tokenizer, max_chunk_size=max_input_size, overlap=100)

    corrected_chunks = []
    for i, chunk in enumerate(chunks):
        print(f"  Processing chunk {i + 1}/{len(chunks)}...")
        corrected = process_single_chunk(chunk['text'], tokenizer, model, max_position_embeddings)
        corrected_chunks.append(corrected)

    merged = merge_chunks(corrected_chunks, overlap=100, tokenizer=tokenizer)
    print(f"  Merged {len(chunks)} chunks into final output")

    return merged


def test_model(model_path, test_examples):
    full_data_sample = []
    print(f"\nLoading model from: {model_path}")

    tokenizer = GPT2Tokenizer.from_pretrained('mission-impossible-lms/partial-reverse-gpt2')
    model = GPT2LMHeadModel.from_pretrained(model_path)
    model.config.pad_token_id = tokenizer.eos_token_id

    model = model.to(DEVICE)
    model.eval()

    max_position_embeddings = model.config.max_position_embeddings
    print(f"Model max position embeddings: {max_position_embeddings}")

    total_count = len(test_examples)
    prediction = []
    actual = []

    with tqdm(test_examples, total=total_count) as pbar:
        for input_corrupted, test_input in pbar:

            if not input_corrupted:
                continue

            try:
                predicted = process_long_text(
                    input_corrupted,
                    tokenizer,
                    model,
                    max_position_embeddings
                )

                prediction.append(predicted)
                actual.append(test_input)

            except Exception as e:
                print(f"\nError processing example: {e}")
                print(f"Input length: {len(tokenizer.encode(input_corrupted))} tokens")
                prediction.append("")
                actual.append(test_input)
                continue

            bleu_accuracy = metrics['BLEU'](prediction, actual)
            em_accuracy = metrics['exact_match'](prediction, actual)
            pbar.set_description(f"BU Accuracy: {bleu_accuracy:.4f},  EM: {em_accuracy:.4f}")
            full_data_sample.append({"input": input_corrupted, "prediction": predicted, "actual": test_input})

    final_em_score = metrics['exact_match'](prediction, actual)
    final_bleu_score = metrics['BLEU'](prediction, actual)
    print(f"\nmodel: {model_path}")
    print(f" Bleu: {final_bleu_score:.4f}")
    print(f"EM: {final_em_score:.4f}")
    return final_em_score, final_bleu_score, full_data_sample


def save_results(results, output_file):
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {output_file}")


def main(model_path, dataset_path, type_of_perturbation):
    test_data_path = f"./test_data_{dataset_path.split('/')[-1].split('.')[0]}_{type_of_perturbation}.json"

    print(f"Reading sentences from {dataset_path}...")
    test_examples = None

    if not Path(test_data_path).exists():
        print(f"{Path(test_data_path).resolve()} not found.\nGenerating training data from {dataset_path}...")
        test_examples = generate_test_data(
            input_file=dataset_path,
            type_of_perturbation=type_of_perturbation)
        save_dataset(test_examples, test_data_path)
    else:
        print(f"Loading training data from {Path(test_data_path).resolve()}...")
        with open(test_data_path, 'r', encoding='utf-8') as f:
            test_examples = json.load(f)

    em_results = {}
    bu_results = {}

    em_results[model_path], bu_results[model_path], full_samples = test_model(model_path, test_examples)
    save_dataset(full_samples, f"./full_samples_{dataset_path.split('/')[-1].split('.')[0]}_{type_of_perturbation}_final.json")

    output_file_em = f"./results_{dataset_path.split('/')[-1].split('.')[0]}_{type_of_perturbation}_exact_match.json"
    output_file_bu = f"./results_{dataset_path.split('/')[-1].split('.')[0]}_{type_of_perturbation}_BLEU.json"
    save_results(em_results, output_file_em)
    save_results(bu_results, output_file_bu)

    print(f"\n{'=' * 80}")
    print("EVALUATION SUMMARY EM")
    print(f"{'=' * 80}")
    for key, value in em_results.items():
        print(f"{key}: {value:.4f}")
    print(f"\n{'=' * 80}")
    print("EVALUATION SUMMARY BLEU")
    print(f"\n{'=' * 80}")
    for key, value in bu_results.items():
        print(f"{key}: {value:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Test fine-tuned GPT-2 model for token reversal',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        '-m', '--model',
        type=str,
        required=True,
        help="Path to fine-tuned model directory"
    )
    parser.add_argument(
        '-p', '--path',
        type=str,
        required=True,
        help="Path to test data file (one example per line)"
    )

    parser.add_argument('-t', '--type',
                        type=str,
                        required=True,
                        help="Type of perturbation (wordHop, partialReverse, localShuffle, etc.)")

    args = parser.parse_args()

    main(args.model, args.path, args.type)


# python evaluation/evaluation.py \
#     -m amirhoseinMhmD/gutenberg-localShuffle-w3 \
#     -p datasets/1k_gutenberg.test \
#     -t localShuffle