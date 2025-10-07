import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import logging
import streamlit as st
from pipeline.rag_pipeline import rag_answer, get_initialized_components
from pipeline.recommendations import get_related_questions
from module import display_listening_tab, display_quiz_tab
from helper.config import DB_PATH, COLLECTION_NAME, LLM_MODEL
import pandas as pd
from datetime import datetime


# interface logger
logger = logging.getLogger("jazz_plp")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s - %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.DEBUG)
logger.propagate = False
app_logger = logging.getLogger("jazz_plp.app")


# streamlit page config
st.set_page_config(page_title="Jazz PLP", layout="wide")
st.set_option("client.showErrorDetails", False)


# Helper
def _log_state(event: str, **extra):
    snapshot = {
        "event": event,
        "query": st.session_state.get("current_query"),
        "pending": st.session_state.get("pending_question"),
        "active_tab": st.session_state.get("active_tab"),
    }
    snapshot.update(extra)
    app_logger.debug("STATE %s", snapshot)


# Load components
@st.cache_resource(show_spinner=False)
def load_components():
    return get_initialized_components()

client, embeddings, llm = load_components()


# Header
st.title("🎵 Music Architect - Jazz Learning Portal")
st.caption(
    f"Connected to Milvus DB: `{os.path.basename(DB_PATH)}` | "
    f"Collection: `{COLLECTION_NAME}` | Model: `{LLM_MODEL}`"
)
st.markdown("Ask a jazz theory question, explore listening examples, and test your knowledge!")


# Session defaults
defaults = {
    "current_query": "",
    "last_answer": "",
    "last_sources": [],
    "last_related_questions": [],
    "recommendations_loading": False,
    "auto_run": False,
    "pending_question": None,
    "active_tab": "Theory",
    "use_reasoning": False,
    "is_processing": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def set_active_tab(name: str):
    st.session_state["active_tab"] = name


# Handle pending question (from recommendations)
if st.session_state.pending_question:
    st.session_state.last_answer = ""
    st.session_state.last_sources = []
    st.session_state.last_related_questions = []
    st.session_state.recommendations_loading = False
    st.session_state.current_query = st.session_state.pending_question
    st.session_state.pending_question = None
    st.session_state.auto_run = True
    _log_state("pending_question_triggered")
    st.rerun()


# Inputs
query = st.text_input(
    "🎶 enter your jazz question:",
    placeholder="e.g. what is a 12-bar blues?",
    value=st.session_state.current_query,
    key="query_input",
)

# Toggle before the button (and disabled during processing)
use_reasoning = st.toggle(
    "Enable reasoning mode (step-by-step explanation)", 
    value=st.session_state.use_reasoning,
    disabled=st.session_state.is_processing,
    key="reasoning_toggle"
)
st.session_state.use_reasoning = use_reasoning

submit = st.button("generate insights")

should_run = False
if submit and query:
    st.session_state.last_answer = ""
    st.session_state.last_sources = []
    st.session_state.last_related_questions = []
    st.session_state.recommendations_loading = False
    st.session_state.current_query = query
    st.session_state.is_processing = True
    _log_state("manual_trigger", current_query=query)
    should_run = True
elif st.session_state.auto_run and st.session_state.current_query:
    should_run = True
    st.session_state.is_processing = True
    _log_state("auto_trigger", current_query=st.session_state.current_query)
    st.session_state.auto_run = False


# Main pipeline
if should_run:
    _log_state("pipeline_start", current_query=st.session_state.current_query)
    with st.spinner("retrieving information..."):
        try:
            # FIX #1: Unpack all 3 values returned by rag_answer
            answer, sources, contexts = rag_answer(
                st.session_state.current_query, 
                client, 
                embeddings, 
                llm,
                reasoned=st.session_state.use_reasoning
            )
            st.session_state.last_answer = answer
            st.session_state.last_sources = sources
            st.session_state.recommendations_loading = True
            st.session_state.is_processing = False
            app_logger.info(
                "pipeline completed for query '%s' with %d sources.",
                st.session_state.current_query, len(sources)
            )
        except Exception as e:
            st.session_state.is_processing = False
            app_logger.exception("pipeline failed")
            st.error(f"error: {e}")
            st.stop()


# Content
if st.session_state.last_answer:

    # Radio used as tab controller
    st.markdown('<div id="tabbar">', unsafe_allow_html=True)
    selected_tab = st.session_state.get("active_tab", "Theory")
    st.radio(
        "",
        ["Theory", "Listening", "Quiz"],
        index=["Theory", "Listening", "Quiz"].index(st.session_state.get("active_tab", "Theory")),
        key="tab_controller",
        horizontal=True,
        label_visibility="collapsed",
        on_change=lambda: st.session_state.update(active_tab=st.session_state.tab_controller),
    )
    st.markdown("</div>", unsafe_allow_html=True)


    selected_tab = st.session_state["active_tab"]

    # Theory Tab
    if selected_tab == "Theory":
        set_active_tab("Theory")
        st.subheader("Answer")
        st.write(st.session_state.last_answer)
        st.markdown("**Sources:** " + ", ".join(st.session_state.last_sources))

    # Listening Tab
    elif selected_tab == "Listening":
        set_active_tab("Listening")
        st.subheader("Jazz Listening Party")
        display_listening_tab(query=st.session_state.current_query, llm=llm)

    # Quiz Tab
    elif selected_tab == "Quiz":
        set_active_tab("Quiz")
        st.subheader("Choose your quiz format")
        display_quiz_tab(
            query=st.session_state.current_query,
            answer=st.session_state.last_answer,
            llm=llm,
        )

    # Recommendations
    st.markdown("---")
    st.subheader("You might also want to learn about:")

    rec_cache_key = f"recommendations_{hash(st.session_state.current_query)}"
    if rec_cache_key in st.session_state:
        st.session_state.last_related_questions = st.session_state[rec_cache_key]
        st.session_state.recommendations_loading = False
    elif st.session_state.recommendations_loading:
        with st.spinner("loading recommendations..."):
            try:
                related_questions = get_related_questions(
                    st.session_state.current_query, client, embeddings, llm, n_recommendations=3
                )
                st.session_state.last_related_questions = related_questions
                st.session_state[rec_cache_key] = related_questions
                st.session_state.recommendations_loading = False
            except Exception as e:
                st.warning(f"could not generate recommendations: {e}")
                st.session_state.last_related_questions = []
                st.session_state.recommendations_loading = False

    if st.session_state.last_related_questions:
        for i, rq in enumerate(st.session_state.last_related_questions):
            if st.button(
                rq,
                key=f"related_{i}_{hash(st.session_state.current_query)}",
                use_container_width=True,
            ):
                st.session_state.pending_question = rq
                st.rerun()
    elif not st.session_state.recommendations_loading:
        st.info("recommendations will appear here once generated.")

# Evaluation & Reflection Section
# Ensure feedback directory exists (relative to project root)
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
feedback_dir = os.path.join(project_root, "data", "evaluation")
os.makedirs(feedback_dir, exist_ok=True)
log_path = os.path.join(feedback_dir, "feedback_log.csv")

st.markdown("---")
st.markdown("#### Feedback")

st.markdown("""
Rate how useful this answer was, and leave a short reflection to help improve the system.
""")

col1, col2, col3 = st.columns([1, 1, 2])
with col1:
    helpfulness = st.slider("Helpfulness", 1, 5, 3, help="Was the answer helpful for your learning?")
with col2:
    clarity = st.slider("Clarity", 1, 5, 3, help="Was the answer clear and easy to follow?")
with col3:
    reflection = st.text_area("Anything else you want to share?", placeholder="What did you learn, or what was missing?")

if st.button("Submit Evaluation"):
    eval_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question": st.session_state.current_query,
        "answer_excerpt": st.session_state.last_answer[:120] + "...",
        "helpfulness": helpfulness,
        "clarity": clarity,
        "reflection": reflection,
    }

    # Append or create CSV
    if os.path.exists(log_path):
        df = pd.read_csv(log_path)
        df = pd.concat([df, pd.DataFrame([eval_entry])], ignore_index=True)
    else:
        df = pd.DataFrame([eval_entry])
    df.to_csv(log_path, index=False)

    st.success("Thank you for your feedback! Your response has been saved.")