import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import time
import json
import hashlib
from dotenv import load_dotenv
from pathlib import Path 
from pymilvus import MilvusClient, DataType, CollectionSchema, FieldSchema
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from tqdm import tqdm 
from src.helper.config import (
    DB_PATH,
    CORPUS_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

# Step 1: Environment setup
os.environ["TOKENIZERS_PARALLELISM"] = "false"
load_dotenv()

def sha1(s: str) -> str:
    """Generates a SHA1 hash of a string."""
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

# Step 2: Load and prepare corpus
if not os.path.exists(CORPUS_PATH):
    raise FileNotFoundError(f"Corpus file not found at {CORPUS_PATH}")

with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    corpus = json.load(f)

docs = [
    Document(
        page_content=item["text"],
        metadata={
            "id": item.get("id"),
            "title": item.get("title"),
            "source": item.get("source"),
            "url": item.get("source_url"),
        },
    )
    for item in corpus
]
print(f"Loaded {len(docs)} documents from corpus.")

# Step 3: Split long documents into smaller chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)
chunks = splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks.")

# Step 4: Connect to Milvus Lite local vector database
client = MilvusClient(DB_PATH)
embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

# Step 5 & 6: Define Milvus schema and Create collection if missing
fields = [
    FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
    FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=256),
    FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=256),
    FieldSchema(name="url", dtype=DataType.VARCHAR, max_length=512),
]

# Create the schema object
schema = CollectionSchema(
    fields=fields, 
    description="Vector store for jazz learning portal chunks",
    enable_dynamic_field=True
)

existing = client.list_collections()
if COLLECTION_NAME not in existing:
    # Don't pass metric_type here - we'll create index manually
    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        consistency_level="Strong",
    )
    print(f"Created new collection: {COLLECTION_NAME}")
else:
    print(f"Collection '{COLLECTION_NAME}' already exists. Appending data.")

# Step 7: Compute embeddings and insert into Milvus
print("\n[STEP 7A] Generating embeddings via OpenAI API (in batches)...")
start_time = time.time()

texts_to_embed = [chunk.page_content for chunk in chunks]
embeddings_list = embeddings.embed_documents(texts_to_embed) 
embedding_duration = time.time() - start_time
print(f"Embeddings generated for {len(chunks)} chunks in {embedding_duration:.2f} seconds.")

print("\n[STEP 7B] Preparing data rows and inserting into Milvus...")
rows = []
for chunk, emb in zip(chunks, embeddings_list):
    meta = chunk.metadata
    unique_id = sha1(meta.get("id", "") + chunk.page_content[:50])
    
    rows.append({
        "id": unique_id,
        "embedding": emb,
        "text": chunk.page_content,
        "title": meta.get("title", ""),
        "source": meta.get("source", ""),
        "url": meta.get("url", ""),
    })

BATCH_SIZE = 5000 
total_inserted = 0

for i in tqdm(range(0, len(rows), BATCH_SIZE), desc=f"Inserting batches into '{COLLECTION_NAME}'"):
    batch = rows[i:i + BATCH_SIZE]
    client.insert(COLLECTION_NAME, batch)
    total_inserted += len(batch)
    
print(f"Total {total_inserted} chunks inserted.")
print("Data insertion complete.")

# Step 8: Create index using pymilvus 2.4.6 MilvusClient API
print("\n[STEP 8] Setting up index...")

# Drop existing index if any
try:
    print("Dropping existing index (if any)...")
    client.drop_index(
        collection_name=COLLECTION_NAME, 
        index_name="embedding"
    )
    print("Old index dropped.")
    time.sleep(1.0)
except Exception as e:
    print(f"No index to drop (OK): {e}")

# Create index - Milvus Lite only supports FLAT, IVF_FLAT, AUTOINDEX
print("Creating AUTOINDEX on 'embedding' field (optimized for Milvus Lite)...")
index_start_time = time.time()

try:
    # Use AUTOINDEX - it's optimized for Milvus Lite and auto-tunes itself
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="embedding",
        index_type="AUTOINDEX",  # Changed from HNSW
        metric_type="COSINE"
        # No params needed for AUTOINDEX
    )
    
    client.create_index(
        collection_name=COLLECTION_NAME,
        index_params=index_params
    )
    
    index_duration = time.time() - index_start_time
    print(f"Index created successfully in {index_duration:.2f} seconds.")
except Exception as e:
    print(f"Failed to create index: {e}")
    raise

print("Waiting for index to be written...")
time.sleep(2.0)

# Step 9: Load the collection to make it searchable
print("\n[STEP 9] Loading collection into memory...")
try:
    # Release first if it was loaded
    try:
        client.release_collection(COLLECTION_NAME)
        time.sleep(0.5)
    except Exception:
        pass
    
    # Now load fresh
    client.load_collection(COLLECTION_NAME)
    print("Collection loaded successfully.")
    
    # Wait for index to be ready
    print("Waiting for index to be fully ready...")
    time.sleep(5.0)
    
    # Verify with test search
    print("Running verification search...")
    test_vec = embeddings.embed_query("test query")
    results = client.search(
        collection_name=COLLECTION_NAME,
        data=[test_vec],
        anns_field="embedding",
        limit=1,
        output_fields=["text"],
    )
    print(f"Index verified! Test search returned {len(results[0])} result(s).")
    
except Exception as e:
    print(f"Error during collection load/verification: {e}")
    raise

client.close()
print(f"\nProcess complete. Database ready at: {DB_PATH}")