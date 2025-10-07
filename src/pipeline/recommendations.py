import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from langchain.schema import HumanMessage
from src.helper.config import COLLECTION_NAME
import streamlit as st

@st.cache_data(show_spinner=False)
def get_related_questions_cached(
    query: str, 
    _client, 
    _embeddings, 
    _llm, 
    n_recommendations: int = 3
) -> list[str]:
    """
    Generate ML-powered related follow-up questions with caching.
    
    Uses RAG to fetch relevant context, then asks LLM to generate
    natural follow-up questions that deepen understanding.
    
    Args:
        query: The user's original question
        _client: MilvusClient instance
        _embeddings: OpenAI embeddings model
        _llm: ChatOpenAI LLM instance
        n_recommendations: Number of questions to generate (default: 3)
    
    Returns:
        List of recommended follow-up questions
    """
    
    # Step 1: Get relevant context from vector DB
    qvec = _embeddings.embed_query(query)
    results = _client.search(
        collection_name=COLLECTION_NAME,
        data=[qvec],
        anns_field="embedding",
        limit=10,  # Get more context for better recommendations
        output_fields=["text", "title"],
    )[0]
    
    # Step 2: Build context string
    context_texts = [r["entity"]["text"] for r in results[:5]]
    context = "\n\n".join(context_texts)
    
    # Step 3: Generate questions using LLM
    prompt = [
        HumanMessage(
            content=(
                f"A jazz student just asked: '{query}'\n\n"
                f"Based on this jazz theory context:\n{context}\n\n"
                f"Generate {n_recommendations} follow-up questions that would help the student "
                "deepen their understanding. Questions should:\n"
                "- Be natural progressions from their original question\n"
                "- Cover related concepts they might want to explore\n"
                "- Range from clarifying details to exploring related topics\n"
                "- Be specific and actionable (not vague)\n\n"
                f"Return ONLY {n_recommendations} questions, one per line, no numbering or bullets."
            )
        )
    ]
    
    response = _llm.invoke(prompt)
    
    # Step 4: Parse and clean questions
    questions = [q.strip() for q in response.content.strip().split('\n') if q.strip()]
    
    # Return exactly n_recommendations (or fewer if LLM returned less)
    return questions[:n_recommendations]


def get_related_questions(
    query: str, 
    client, 
    embeddings, 
    llm, 
    n_recommendations: int = 3
) -> list[str]:
    """
    Wrapper function for cached recommendations.
    This allows the function to be imported with its original name.
    """
    return get_related_questions_cached(query, client, embeddings, llm, n_recommendations)