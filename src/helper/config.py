import os

# Base paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))

# Path to local Milvus Lite database file
DB_PATH = os.path.join(BASE_DIR, "jazz_plp.db")

# Path to jazz corpus JSON data
CORPUS_PATH = os.path.join(BASE_DIR, "data/corpus/jazz_corpus.json")

# Collection name in Milvus
COLLECTION_NAME = "jazz_plp_chunks"


# Model settings
EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_DIM = 3072

LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.3

# Text splitting parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
