import os
import sys
import numpy as np
import pytest

# Dynamically add the 'src' directory to the Python path to allow importing our search module
# This ensures the tests can run from the root directory without ModuleNotFoundErrors
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

# Import the core mathematical function we want to test
from src.search import calculate_cosine_similarity


def test_identical_vectors():
    """
    Validates that identical vectors yield a cosine similarity of approximately 1.0.

    Parameters:
        None

    Returns:
        None (Raises AssertionError via pytest if the test fails)

    Example:
        Query: [1.0, 0.0], Document: [[1.0, 0.0]] -> Similarity: [1.0]
    """
    try:
        # Define a simple 1D query vector pointing along the X-axis
        query_vector = np.array([1.0, 0.0])

        # Define a 2D document matrix containing the exact same vector
        # We use a 2D matrix to mimic the N x D shape of our real embeddings
        doc_vectors = np.array([[1.0, 0.0]])

        # Execute the similarity calculation using our vectorized function
        similarities = calculate_cosine_similarity(query_vector, doc_vectors)

        # Assert that the similarity is 1.0. We use np.isclose to handle
        # potential floating-point precision issues inherent to NumPy
        assert np.isclose(similarities[0], 1.0), f"Expected 1.0 for identical vectors, but got {similarities[0]}"

    except Exception as e:
        # Catch any unexpected runtime errors during the math calculation and fail the test cleanly
        pytest.fail(f"test_identical_vectors encountered an unexpected error: {e}")


def test_orthogonal_vectors():
    """
    Validates that orthogonal (perpendicular) vectors yield a cosine similarity of 0.0.

    Parameters:
        None

    Returns:
        None

    Example:
        Query: [1.0, 0.0], Document: [[0.0, 1.0]] -> Similarity: [0.0]
    """
    try:
        # Define a 1D query vector pointing along the X-axis
        query_vector = np.array([1.0, 0.0])

        # Define a 2D document matrix with a vector pointing along the Y-axis (90 degrees apart)
        doc_vectors = np.array([[0.0, 1.0]])

        # Compute the cosine similarity
        similarities = calculate_cosine_similarity(query_vector, doc_vectors)

        # The dot product of orthogonal vectors is 0, so similarity must be 0.0
        assert np.isclose(similarities[0], 0.0), f"Expected 0.0 for orthogonal vectors, but got {similarities[0]}"

    except Exception as e:
        # Robust error handling for unexpected exceptions
        pytest.fail(f"test_orthogonal_vectors encountered an unexpected error: {e}")


def test_opposite_vectors():
    """
    Validates that opposite vectors (180 degrees apart) yield a cosine similarity of -1.0.

    Parameters:
        None

    Returns:
        None

    Example:
        Query: [1.0, 0.0], Document: [[-1.0, 0.0]] -> Similarity: [-1.0]
    """
    try:
        # Define a 1D query vector pointing along the positive X-axis
        query_vector = np.array([1.0, 0.0])

        # Define a 2D document matrix with a vector pointing along the negative X-axis
        doc_vectors = np.array([[-1.0, 0.0]])

        # Compute the cosine similarity
        similarities = calculate_cosine_similarity(query_vector, doc_vectors)

        # Vectors pointing in exactly opposite directions must have a similarity of -1.0
        assert np.isclose(similarities[0], -1.0), f"Expected -1.0 for opposite vectors, but got {similarities[0]}"

    except Exception as e:
        # Catch and report any execution failures
        pytest.fail(f"test_opposite_vectors encountered an unexpected error: {e}")


def test_multiple_documents_vectorization():
    """
    Validates that the function correctly processes a matrix of multiple document vectors simultaneously.

    Parameters:
        None

    Returns:
        None
    """
    try:
        # Define a 1D query vector
        query_vector = np.array([1.0, 0.0])

        # Define a 2D matrix containing 3 distinct documents (identical, orthogonal, opposite)
        doc_vectors = np.array([
            [1.0, 0.0],  # Should score 1.0
            [0.0, 1.0],  # Should score 0.0
            [-1.0, 0.0]  # Should score -1.0
        ])

        # Compute similarities for all documents in one vectorized operation
        similarities = calculate_cosine_similarity(query_vector, doc_vectors)

        # Assert the output shape matches the number of documents in the matrix
        assert similarities.shape == (3,), f"Expected shape (3,), got {similarities.shape}"

        # Assert the scores match expected geometric values
        expected_scores = [1.0, 0.0, -1.0]
        assert np.allclose(similarities, expected_scores), f"Expected {expected_scores}, got {similarities}"

    except Exception as e:
        # Fail gracefully on exception
        pytest.fail(f"test_multiple_documents_vectorization encountered an error: {e}")