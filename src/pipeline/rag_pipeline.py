import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from dotenv import load_dotenv
from pymilvus import MilvusClient
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.schema import Document, HumanMessage
from src.helper.config import (
    DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    LLM_MODEL,
    LLM_TEMPERATURE,
)
import streamlit as st
import time

# Load environment variables
load_dotenv()


# Step 0: Ensure the index and collection are ready for searching
@st.cache_resource
def initialize_models_and_db():
    print("--- Milvus & Model Initialization (Cached) ---")

    # 1. Initialize components
    client = MilvusClient(DB_PATH)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)

    # 2. Release collection first (if it was loaded)
    try:
        client.release_collection(COLLECTION_NAME)
        print(f"Released collection '{COLLECTION_NAME}'.")
        time.sleep(0.5)
    except Exception:
        print("Collection wasn't loaded yet (OK).")

    # 3. Verify index exists
    try:
        index_info = client.describe_index(COLLECTION_NAME, index_name="embedding")
        print(f"Index verified: {index_info}")
    except Exception as e:
        print(f"Index issue detected: {e}")
        print("Rebuilding index...")
        try:
            client.drop_index(COLLECTION_NAME, field_name="embedding")
        except Exception:
            pass

        index_params = {
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {"M": 8, "efConstruction": 64},
        }
        client.create_index(
            collection_name=COLLECTION_NAME,
            field_name="embedding",
            index_params=index_params,
            index_name="embedding",
        )
        print("Index rebuilt successfully.")
        time.sleep(1.0)

    # 4. Load collection
    try:
        client.load_collection(COLLECTION_NAME)
        print(f"Collection '{COLLECTION_NAME}' loaded successfully.")
    except Exception as e:
        raise RuntimeError(f"Failed to load collection: {e}")

    # 5. Wait for index to be fully ready
    print("Waiting for index to be fully ready...")
    time.sleep(3.0)

    # 6. Verify with a test search
    try:
        test_vec = embeddings.embed_query("test")
        client.search(
            collection_name=COLLECTION_NAME,
            data=[test_vec],
            anns_field="embedding",
            limit=1,
            output_fields=["text"],
        )
        print("Test search successful - index is ready!")
    except Exception as e:
        raise RuntimeError(f"Index still not ready after load: {e}")

    print("Synchronization complete.\n")
    return client, embeddings, llm


def get_initialized_components():
    """Runs the cached initialization and returns the client, embeddings, and llm."""
    return initialize_models_and_db()



# Step 1: HyDE expansion
def hyde_expand(query: str, llm, embeddings) -> str:
    """Generate a short factual note that could answer the user's jazz question."""
    prompt = [
        HumanMessage(
            content=(
                "You are an expert jazz historian and theory educator. "
                "Write a concise factual note (80-120 words) that could plausibly answer "
                f"the following jazz question:\n\n{query}\n\n"
                "Avoid speculation or opinions. Use accurate musical terminology."
            )
        )
    ]
    response = llm.invoke(prompt)
    return response.content.strip()



# Step 2: Retrieve relevant chunks using HyDE
def retrieve_with_hyde(query: str, client, embeddings, llm, top_k: int = 6):
    pseudo_answer = hyde_expand(query, llm, embeddings)
    qvec = embeddings.embed_query(pseudo_answer)
    results = client.search(
        collection_name=COLLECTION_NAME,
        data=[qvec],
        anns_field="embedding",
        limit=top_k,
        output_fields=["text", "title", "url", "source"],
    )[0]

    docs = [
        Document(
            page_content=r["entity"]["text"],
            metadata={
                "title": r["entity"].get("title"),
                "url": r["entity"].get("url"),
                "source": r["entity"].get("source"),
            },
        )
        for r in results
    ]
    return docs



# Step 3: Generate grounded answer
def generate_answer(query: str, docs: list[Document], llm, reasoned: bool = False):
    """Generate grounded answer (optionally with reasoning steps)."""
    context = "\n\n".join([d.page_content for d in docs])

    if reasoned:
        # reasoning mode (Chain-of-Thought style)
        prompt = [
            HumanMessage(
                content=(
                    "You are a jazz theory tutor.\n"
                    "Think step by step before answering.\n"
                    "Use reasoning grounded in musical theory and cite sources when relevant.\n\n"
                    f"Context:\n{context}\n\n"
                    f"Question: {query}\n\n"
                    "Let's reason step by step, then give a concise final answer."
                )
            )
        ]
    else:
        # original prompt (persona)
        prompt = [
            HumanMessage(
                content=(
                    "System Role: You are a professional jazz tutor and theory expert.\n"
                    "Task: Based on the provided context, answer the student's question clearly and factually.\n"
                    "Include brief inline citations using [title]. Avoid speculation.\n\n"
                    f"Context:\n{context}\n\n"
                    f"Student Question: {query}\n\n"
                    "Format your answer in 1-2 concise, well-structured paragraphs."
                )
            )
        ]

    response = llm.invoke(prompt)
    return response.content.strip()



# Step 4: End-to-end RAG wrapper
def rag_answer(query: str, client, embeddings, llm, reasoned: bool = False):
    """Retrieve → generate → return (answer, sources, contexts)."""
    docs = retrieve_with_hyde(query, client, embeddings, llm)
    answer = generate_answer(query, docs, llm, reasoned=reasoned)
    sources = [d.metadata.get("title", "unknown") for d in docs]
    contexts = [d.page_content for d in docs]
    return answer, sources, contexts
