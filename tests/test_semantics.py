import os
import json
import numpy as np
import pytest
from sentence_transformers import SentenceTransformer

# Absolute import from our src module
from src.search import calculate_cosine_similarity


@pytest.fixture(scope="module")
def search_assets():
    """
    Pytest fixture to load the embedding model and index data once per test session.
    This prevents the overhead of reloading the 120MB model for every single test function.

    Returns:
        tuple: (model, doc_vectors, metadata)
    """
    try:
        # Define absolute paths to ensure the test runs regardless of terminal directory
        project_root = os.path.dirname(os.path.dirname(__file__))
        index_dir = os.path.join(project_root, "index")
        embeddings_path = os.path.join(index_dir, "embeddings.npy")
        metadata_path = os.path.join(index_dir, "metadata.json")

        # Load the pre-computed document vectors
        doc_vectors = np.load(embeddings_path)

        # Load the original text mapping
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        # Initialize the embedding model
        model = SentenceTransformer('all-MiniLM-L6-v2')

        return model, doc_vectors, metadata

    except FileNotFoundError as e:
        # Fail the entire test module cleanly if the index hasn't been built yet
        pytest.fail(f"Required index files not found. Run build_index.py first. Error: {e}")
    except Exception as e:
        pytest.fail(f"Unexpected error loading search assets: {e}")


def test_semantic_retrieval_no_keyword_overlap(search_assets):
    """
    Validates that the system can retrieve a conceptually relevant document
    even when the query shares absolutely no keywords with the target text.
    """
    try:
        # Unpack the initialized assets from the fixture
        model, doc_vectors, metadata = search_assets

        # Test Query: "Middle East energy transportation stopped"
        # Target Document (Index 3): "Authorities have halted oil export flows from the main pipeline in southern Iraq..."
        # Notice: No shared words between the query and the target document.
        query = "Middle East energy transportation stopped"

        # Embed the query into a 384-dimensional vector
        query_vector = model.encode(query)

        # Calculate cosine similarity against the entire document matrix
        similarities = calculate_cosine_similarity(query_vector, doc_vectors)

        # Get the index of the absolute highest scoring document
        top_match_idx = np.argmax(similarities)

        # Retrieve the document from the metadata
        top_document = metadata[top_match_idx]

        # Assert that the top match is the Iraq pipeline article (which is doc_id 3 in our corpus)
        assert top_document['doc_id'] == 3, (
            f"Semantic match failed. Expected doc_id 3, but got {top_document['doc_id']}. "
            f"Matched text: {top_document['text']}"
        )

    except AssertionError as e:
        # Re-raise assertion errors so pytest registers the specific failure
        raise e
    except Exception as e:
        # Catch and report any unexpected runtime errors during the retrieval process
        pytest.fail(f"Semantic retrieval test encountered an error: {e}")