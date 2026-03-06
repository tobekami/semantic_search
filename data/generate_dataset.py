import os
import pandas as pd
from datasets import load_dataset


def generate_sample_data(output_path: str, num_samples: int = 500):
    """
    Fetches a subset of the AG News dataset and saves it as a CSV.
    """
    print(f"Downloading {num_samples} samples from AG News...")

    # Load just the beginning of the train split to save bandwidth
    dataset = load_dataset("ag_news", split=f"train[:{num_samples}]")

    # Convert to pandas DataFrame for easy manipulation
    df = dataset.to_pandas()

    # Combine Title and Description for richer semantic context
    df['text'] = df['text'].str.strip()

    # Keep only the relevant columns and rename for clarity
    df = df[['text', 'label']]
    df['doc_id'] = df.index

    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path} with {len(df)} records.")


if __name__ == "__main__":
    # Define the path relative to the script execution
    output_file = os.path.join(os.path.dirname(__file__), "corpus.csv")
    generate_sample_data(output_file)