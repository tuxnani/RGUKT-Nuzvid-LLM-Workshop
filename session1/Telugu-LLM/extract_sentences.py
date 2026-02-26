import random
import argparse

def load_sentences_with_freq(filename):
    """Reads file where each line is 'sentence <whitespace> frequency'.
       Returns list of (sentence, frequency) tuples."""
    data = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            # Split on ANY whitespace (space, tab, etc.) from the right, max 1 split
            parts = line.rsplit(None, 1)
            if len(parts) != 2:
                print(f"Warning: line {line_num} does not have the expected format, skipping.")
                continue
            sentence, freq_str = parts
            try:
                freq = int(freq_str)
            except ValueError:
                print(f"Warning: line {line_num} has invalid frequency '{freq_str}', skipping.")
                continue
            data.append((sentence, freq))
    return data

def filter_by_word_count(data, min_words):
    """Keep only sentences with word count > min_words."""
    filtered = []
    for sentence, freq in data:
        word_count = len(sentence.split())
        if word_count > min_words:
            filtered.append((sentence, freq))
    return filtered

def main():
    parser = argparse.ArgumentParser(description="Extract ~2000 sentences with >7 words from a frequency file (tab or space separated).")
    parser.add_argument("input_file", help="Path to the input file (sentence <tab/space> frequency per line)")
    parser.add_argument("output_file", help="Path to the output file (one sentence per line)")
    parser.add_argument("--min-words", type=int, default=7, help="Minimum number of words (default: 7)")
    parser.add_argument("--num-sentences", type=int, default=2000, help="Approximate number of sentences to extract (default: 2000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    args = parser.parse_args()

    # Set random seed
    random.seed(args.seed)

    # Step 1: Load data
    print(f"Loading data from {args.input_file}...")
    all_data = load_sentences_with_freq(args.input_file)
    print(f"Total sentences loaded: {len(all_data)}")

    # Step 2: Filter by word count
    print(f"Filtering sentences with > {args.min_words} words...")
    filtered_data = filter_by_word_count(all_data, args.min_words)
    print(f"Sentences after filtering: {len(filtered_data)}")

    if len(filtered_data) == 0:
        print("No sentences meet the word count criterion. Exiting.")
        return

    # Step 3: Sample approximately args.num_sentences
    num_to_sample = min(args.num_sentences, len(filtered_data))
    if num_to_sample < args.num_sentences:
        print(f"Warning: only {len(filtered_data)} sentences available, taking all.")
    else:
        print(f"Randomly sampling {num_to_sample} sentences...")

    # Simple random sampling (ignores frequency)
    sampled = random.sample(filtered_data, num_to_sample)

    # Step 4: Write to output file
    print(f"Writing to {args.output_file}...")
    with open(args.output_file, 'w', encoding='utf-8') as out_f:
        for sentence, _ in sampled:
            out_f.write(sentence + '\n')

    print("Done!")

if __name__ == "__main__":
    main()