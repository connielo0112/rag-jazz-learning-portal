import streamlit as st
from langchain.schema import HumanMessage
import random
import json
import re
import logging

logger = logging.getLogger("jazz_plp.quiz")
logger.setLevel(logging.DEBUG)


# Helper functions
def _parse_quiz_json(raw_text: str) -> dict:
    """Extract and parse the first JSON object from an LLM response."""
    text = (raw_text or "").strip()
    if not text:
        logger.warning("Quiz generator returned an empty response.")
        raise ValueError("Empty response from quiz generator.")

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            logger.warning("Quiz generator response did not contain JSON: %s", text[:200])
            raise ValueError("No JSON object found in quiz response.")
        data = json.loads(match.group(0))
    logger.debug("Parsed quiz JSON keys: %s", list(data.keys()))
    return data


# Quiz generation functions
@st.cache_data(show_spinner=False)
def generate_multiple_choice_quiz_cached(query: str, answer: str, _llm) -> dict:
    """Generate a multiple choice question based on the learning content. Cached."""
    
    prompt = [
        HumanMessage(
            content=(
                f"Based on this jazz learning interaction:\n\n"
                f"Student Question: {query}\n"
                f"Answer Provided: {answer}\n\n"
                f"Create ONE challenging multiple-choice question that tests understanding of the key concepts.\n\n"
                f"Return ONLY a JSON object:\n"
                "{\n"
                '  "question": "Clear, specific question about the content",\n'
                '  "options": ["A) First option", "B) Second option", "C) Third option", "D) Fourth option"],\n'
                '  "correct_answer": "A",\n'
                '  "explanation": "Detailed explanation of why this is correct and why others are wrong"\n'
                "}\n\n"
                "Make it specific to what was just learned, not generic."
            )
        )
    ]
    
    try:
        logger.debug(
            "Requesting multiple choice quiz | query_len=%d | answer_len=%d", 
            len(query or ""), 
            len(answer or "")
        )
        response = _llm.invoke(prompt)
        quiz_data = _parse_quiz_json(response.content)
        quiz_data["type"] = "multiple_choice"
        logger.debug("Multiple choice quiz generated with %d options.", len(quiz_data.get("options", [])))
        return quiz_data
    except Exception as e:
        logger.exception("Multiple choice quiz generation failed.")
        st.error(f"Quiz generation failed: {e}")
        return None


@st.cache_data(show_spinner=False)
def generate_matching_quiz_cached(query: str, answer: str, _llm) -> dict:
    """Generate a matching quiz with terms and definitions. Cached."""
    
    prompt = [
        HumanMessage(
            content=(
                f"Based on this jazz learning interaction:\n\n"
                f"Student Question: {query}\n"
                f"Answer Provided: {answer}\n\n"
                f"Create a matching exercise with 5 terms and their corresponding definitions/descriptions.\n\n"
                f"Return ONLY a JSON object:\n"
                "{\n"
                '  "terms": ["Term 1", "Term 2", "Term 3", "Term 4", "Term 5"],\n'
                '  "definitions": ["Definition for Term 1", "Definition for Term 2", "Definition for Term 3", "Definition for Term 4", "Definition for Term 5"],\n'
                '  "correct_pairs": {"Term 1": "Definition for Term 1", "Term 2": "Definition for Term 2", ...}\n'
                "}\n\n"
                "Terms should be jazz concepts, chord names, scales, or terminology from the content."
            )
        )
    ]
    
    try:
        logger.debug(
            "Requesting matching quiz | query_len=%d | answer_len=%d", 
            len(query or ""), 
            len(answer or "")
        )
        response = _llm.invoke(prompt)
        quiz_data = _parse_quiz_json(response.content)
        quiz_data["type"] = "matching"
        logger.debug("Matching quiz generated with %d terms.", len(quiz_data.get("terms", [])))
        return quiz_data
    except Exception as e:
        logger.exception("Matching quiz generation failed.")
        st.error(f"Matching quiz generation failed: {e}")
        return None


# Quiz display functions
def display_multiple_choice(quiz_data: dict, query_hash: str):
    """Display a multiple choice quiz."""
    
    logger.debug(
        "Render multiple choice quiz | hash=%s | answered=%s",
        query_hash,
        st.session_state.get(f"mc_answered_{query_hash}", False)
    )

    st.markdown(f"### {quiz_data['question']}")
    
    # Check if already answered - use query_hash for stable keys
    answer_key = f"mc_answered_{query_hash}"
    if answer_key not in st.session_state:
        st.session_state[answer_key] = False
    
    # Display options
    user_answer = st.radio(
        "Select your answer:",
        quiz_data['options'],
        key=f"mc_answer_{query_hash}",
        disabled=st.session_state[answer_key]
    )
    
    # Submit button with stable key
    if st.button(
        "Submit Answer", 
        key=f"mc_submit_{query_hash}", 
        type="primary", 
        disabled=st.session_state[answer_key]
    ):
        st.session_state[answer_key] = True
        user_letter = user_answer.split(")")[0].strip()
        correct_letter = quiz_data['correct_answer']
        logger.info(
            "Multiple choice submitted | hash=%s | user_answer=%s | correct=%s",
            query_hash,
            user_letter,
            correct_letter
        )
    
    # Show results if answered
    if st.session_state[answer_key]:
        user_letter = user_answer.split(")")[0].strip()
        correct_letter = quiz_data['correct_answer']
        
        if user_letter == correct_letter:
            st.success("✅ Correct! Excellent work!")
        else:
            correct_option = next(
                opt for opt in quiz_data['options'] 
                if opt.startswith(correct_letter)
            )
            st.error(f"❌ Not quite. The correct answer is: {correct_option}")
        
        st.info(f"**Explanation:** {quiz_data['explanation']}")
        logger.debug("Displayed multiple choice feedback | hash=%s", query_hash)


def display_matching(quiz_data: dict, query_hash: str):
    """Display a matching quiz."""
    
    logger.debug(
        "Render matching quiz | hash=%s | answered=%s",
        query_hash,
        st.session_state.get(f"matching_answered_{query_hash}", False)
    )

    terms = quiz_data.get("terms", [])
    definitions = quiz_data.get("definitions", [])
    correct_pairs = quiz_data.get("correct_pairs", {})
    
    # Shuffle definitions for the quiz - use query_hash for stable state
    shuffle_key = f"shuffled_defs_{query_hash}"
    if shuffle_key not in st.session_state:
        shuffled = definitions.copy()
        random.shuffle(shuffled)
        st.session_state[shuffle_key] = shuffled
    
    shuffled_defs = st.session_state[shuffle_key]
    
    # Check if already answered
    answered_key = f"matching_answered_{query_hash}"
    if answered_key not in st.session_state:
        st.session_state[answered_key] = False
    
    # Create selection interface
    user_matches = {}
    form_key = f"matching_form_{query_hash}"
    
    st.markdown("**Select the matching definition for each term:**")
    st.markdown("")
    
    with st.form(form_key):
        for idx, term in enumerate(terms):
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown(f"**{idx + 1}. {term}**")
            
            with col2:
                select_key = f"match_{query_hash}_{idx}"
                selected = st.selectbox(
                    "Choose definition:",
                    ["Select..."] + shuffled_defs,
                    key=select_key,
                    label_visibility="collapsed",
                    disabled=st.session_state[answered_key]
                )
                user_matches[term] = selected if selected != "Select..." else None
        
        submitted = st.form_submit_button(
            "Check Answers",
            type="primary",
            disabled=st.session_state[answered_key]
        )
    
    st.markdown("---")
    
    if submitted and not st.session_state[answered_key]:
        # Ensure all terms have a selected match before evaluating
        if any(match is None for match in user_matches.values()):
            st.warning("Please choose a definition for every term before checking your answers.")
        else:
            st.session_state[answered_key] = True
            logger.info("Matching quiz submitted | hash=%s", query_hash)

    # Show results if answered
    if st.session_state[answered_key]:
        st.markdown("### Results:")
        
        for term, user_def in user_matches.items():
            correct_def = correct_pairs.get(term)
            
            if user_def == correct_def:
                st.success(f"**{term}** → {user_def}")
            else:
                st.error(f"**{term}**")
                st.markdown(f"   - Your answer: {user_def if user_def else '*(not answered)*'}")
                st.markdown(f"   - Correct answer: {correct_def}")
        
        logger.debug("Displayed matching quiz feedback | hash=%s", query_hash)
        st.markdown("---")


# State management functions
def _reset_multiple_choice_state(query_hash: str):
    """Clear multiple choice selections for the given query hash."""
    st.session_state.pop(f"mc_answered_{query_hash}", None)
    st.session_state.pop(f"mc_answer_{query_hash}", None)
    st.session_state.pop(f"mc_submit_{query_hash}", None)
    logger.debug("Reset multiple choice state | hash=%s", query_hash)


def _reset_matching_state(query_hash: str):
    """Clear matching selections for the given query hash."""
    st.session_state.pop(f"matching_answered_{query_hash}", None)
    st.session_state.pop(f"shuffled_defs_{query_hash}", None)
    st.session_state.pop(f"matching_form_{query_hash}", None)
    prefix = f"match_{query_hash}_"
    for key in list(st.session_state.keys()):
        if key.startswith(prefix):
            st.session_state.pop(key, None)
    logger.debug("Reset matching state | hash=%s", query_hash)


# Main tab display function
def display_quiz_tab(query: str = None, answer: str = None, llm=None):
    """
    Render the quiz tab with interactive quiz formats.
    
    Args:
        query: User's current question
        answer: RAG-generated answer
        llm: ChatOpenAI instance for quiz generation
    """
    
    # Show placeholder if no query/answer yet
    if not query or not answer:
        st.markdown("#### What each format offers:")
        st.markdown("""
        - **Multiple Choice**: Answer questions to test your understanding
        - **Matching**: Connect terms with their definitions
        """)
        return
    
    # Create stable cache key based on query
    query_hash = str(hash(query + answer))
    mc_cache_key = f"mc_quiz_{query_hash}"
    match_cache_key = f"match_quiz_{query_hash}"
    quiz_type_key = f"quiz_type_{query_hash}"
    
    # Initialize quiz type for this query
    if quiz_type_key not in st.session_state:
        st.session_state[quiz_type_key] = None
    
    logger.debug(
        "Render quiz tab | hash=%s | current_type=%s",
        query_hash,
        st.session_state[quiz_type_key]
    )
    
    # Two-column layout for quiz format buttons
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button(
            "📝 Multiple Choice",
            key=f"btn_mc_{query_hash}",
            use_container_width=True,
            help="Test comprehension with questions"
        ):
            # Set quiz type - generation happens below
            st.session_state[quiz_type_key] = "multiple_choice"
            logger.info("Quiz format selected | hash=%s | type=multiple_choice", query_hash)
    
    with col2:
        if st.button(
            "🔗 Matching",
            key=f"btn_match_{query_hash}",
            use_container_width=True,
            help="Match terms with definitions"
        ):
            # Set quiz type - generation happens below
            st.session_state[quiz_type_key] = "matching"
            logger.info("Quiz format selected | hash=%s | type=matching", query_hash)
    
    # Display the quiz based on selected type
    current_quiz_type = st.session_state[quiz_type_key]
    
    if current_quiz_type == "multiple_choice":
        # Generate if not cached
        if mc_cache_key not in st.session_state:
            with st.spinner("Generating multiple choice quiz..."):
                quiz_data = generate_multiple_choice_quiz_cached(query, answer, llm)
                if quiz_data:
                    st.session_state[mc_cache_key] = quiz_data
                else:
                    st.error("Failed to generate quiz. Please try again.")
                    st.session_state[quiz_type_key] = None
                    return
        
        display_multiple_choice(st.session_state[mc_cache_key], query_hash)
    
    elif current_quiz_type == "matching":
        # Generate if not cached
        if match_cache_key not in st.session_state:
            with st.spinner("Generating matching quiz..."):
                quiz_data = generate_matching_quiz_cached(query, answer, llm)
                if quiz_data:
                    st.session_state[match_cache_key] = quiz_data
                else:
                    st.error("Failed to generate quiz. Please try again.")
                    st.session_state[quiz_type_key] = None
                    return
        
        display_matching(st.session_state[match_cache_key], query_hash)
    
    else:
        # No quiz type selected yet, show info
        logger.debug("No quiz format selected yet | hash=%s", query_hash)
        st.markdown("#### What each format offers:")
        st.markdown("""
        - **Multiple Choice**: Answer questions to test your understanding
        - **Matching**: Connect terms with their definitions
        """)
    
    # Reset button to generate a new quiz
    if current_quiz_type:
        if st.button(
            "🔁 Try Another Question", 
            key=f"refresh_quiz_{query_hash}", 
            use_container_width=False
        ):
            if current_quiz_type == "multiple_choice":
                generate_multiple_choice_quiz_cached.clear()
                st.session_state.pop(mc_cache_key, None)
                _reset_multiple_choice_state(query_hash)
            elif current_quiz_type == "matching":
                generate_matching_quiz_cached.clear()
                st.session_state.pop(match_cache_key, None)
                _reset_matching_state(query_hash)
            
            logger.info("Quiz cache cleared for hash %s", query_hash)
            st.session_state[quiz_type_key] = None
            st.rerun()