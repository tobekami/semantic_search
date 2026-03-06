import os
import json
import argparse
import numpy as np
from sentence_transformers import SentenceTransformer


def calculate_cosine_similarity(query_vector: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
    """
    Computes the cosine similarity between a 1D query vector and a 2D matrix of document vectors.
    """
    # Calculate the dot product between the query and all documents
    dot_products = np.dot(doc_vectors, query_vector)

    # Calculate the L2 norm (magnitude) of the query vector
    query_norm = np.linalg.norm(query_vector)

    # Calculate the L2 norms of all document vectors
    doc_norms = np.linalg.norm(doc_vectors, axis=1)

    # Compute cosine similarity (adding a tiny epsilon to avoid division by zero)
    similarities = dot_products / (query_norm * doc_norms + 1e-10)

    return similarities


def search(query: str, top_k: int = 5):
    """
    Embeds the query, compares it against the index, and prints the top-k results.
    """
    project_root = os.path.dirname(os.path.dirname(__file__))
    index_dir = os.path.join(project_root, "index")
    embeddings_path = os.path.join(index_dir, "embeddings.npy")
    metadata_path = os.path.join(index_dir, "metadata.json")

    if not os.path.exists(embeddings_path) or not os.path.exists(metadata_path):
        print("Error: Index files not found. Please run src/build_index.py first.")
        return

    # 1. Load the index and metadata
    doc_vectors = np.load(embeddings_path)
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    # 2. Embed the search query
    model_name = 'all-MiniLM-L6-v2'
    model = SentenceTransformer(model_name)
    query_vector = model.encode(query)

    # 3. Calculate similarities
    similarities = calculate_cosine_similarity(query_vector, doc_vectors)

    # 4. Get the indices of the top-k most similar documents
    # argsort sorts ascending, so we take the last 'k' elements and reverse them
    top_indices = np.argsort(similarities)[-top_k:][::-1]

    # 5. Display results
    print(f"\n--- Top {top_k} Results for: '{query}' ---")
    for rank, idx in enumerate(top_indices, start=1):
        score = similarities[idx]
        doc = metadata[idx]
        print(f"\n{rank}. [Score: {score:.4f}] Label: {doc['label']}")
        print(f"Text: {doc['text']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semantic Search Retrieval from Scratch")
    parser.add_argument("--query", type=str, required=True, help="The text to search for")
    parser.add_argument("--k", type=int, default=3, help="Number of results to return")

    args = parser.parse_args()
    search(args.query, args.k)