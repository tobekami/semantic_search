# Semantic Search Engine (From Scratch)

This repository contains a foundational semantic search engine built from scratch. It demonstrates how to ingest text data, generate dense vector representations using Transformer models, and retrieve semantically similar documents using custom linear algebra (Cosine Similarity) instead of relying on a managed vector database.

## Architecture and Stack

* **Language:** Python 3
* **Data Ingestion:** Hugging Face `datasets` (AG News subset), `pandas`
* **Embedding Model:** `sentence-transformers` (`all-MiniLM-L6-v2`)
* **Vector Indexing & Retrieval:** Raw `numpy` arrays
* **Testing:** `pytest` (TDD methodology)

## Project Setup

1. **Install Dependencies**
Ensure you have Python installed, then install the required libraries:

```powershell
pip install -r requirements.txt

```

2. **Generate the Dataset**
Fetch the 500-row sample corpus:

```powershell
python data/generate_dataset.py

```

3. **Build the Vector Index**
Embed the text corpus and save the mathematical index:

```powershell
python src/build_index.py

```

## Usage

Query the search engine using the CLI. The system will retrieve documents based on conceptual meaning, even if there is no direct keyword overlap.

```powershell
python src/search.py --query "Middle East oil exports" --k 3

```

## Testing

The project includes a robust test suite covering both the mathematical foundation and the semantic matching accuracy.

Run the test suite:

```powershell
pytest

```