import os
import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def build_index(data_path: str, index_dir: str):
    """
    Embeds the text corpus and saves the vectors and metadata.
    """
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)

    # Initialize the embedding model
    model_name = 'all-MiniLM-L6-v2'
    print(f"Loading SentenceTransformer model: {model_name}...")
    model = SentenceTransformer(model_name)

    # Generate embeddings (this returns a NumPy array)
    texts = df['text'].tolist()
    print(f"Encoding {len(texts)} documents. This may take a moment...")
    embeddings = model.encode(texts, show_progress_bar=True)

    # Ensure index directory exists
    os.makedirs(index_dir, exist_ok=True)

    # Save the dense vector matrix (N documents x 384 dimensions)
    embeddings_path = os.path.join(index_dir, "embeddings.npy")
    np.save(embeddings_path, embeddings)
    print(f"Saved embeddings to {embeddings_path}. Matrix shape: {embeddings.shape}")

    # Save metadata (mapping matrix row indices to the actual text)
    metadata_path = os.path.join(index_dir, "metadata.json")
    metadata = df.to_dict(orient="records")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved metadata to {metadata_path}.")


if __name__ == "__main__":
    # Define paths relative to the project root
    project_root = os.path.dirname(os.path.dirname(__file__))
    data_file = os.path.join(project_root, "data", "corpus.csv")
    index_directory = os.path.join(project_root, "index")

    if not os.path.exists(data_file):
        print("Error: corpus.csv not found. Run data/generate_dataset.py first.")
    else:
        build_index(data_file, index_directory)