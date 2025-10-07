import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import re
import io
import json
import tempfile
import os
from pathlib import Path
from difflib import SequenceMatcher
from langchain.schema import HumanMessage
from src.helper.config import BASE_DIR
import soundfile as sf
import streamlit as st
import pretty_midi


# Convert full MIDI → WAV for playable audio
def midi_to_audio_bytes(midi_path):
    """Convert a full MIDI file to WAV audio bytes for playback using pretty_midi."""
    try:
        # Load MIDI file
        midi_data = pretty_midi.PrettyMIDI(str(midi_path))
        
        # Try different soundfont paths
        soundfont_paths = [
            os.path.expanduser("~/.fluidsynth/FluidR3_GM.sf2"),
            os.path.expanduser("~/.fluidsynth/default_sound_font.sf2"),
        ]
        
        working_soundfont = None
        for sf_path in soundfont_paths:
            if os.path.exists(sf_path):
                working_soundfont = sf_path
                break
        
        if not working_soundfont:
            st.warning("No working soundfont found for MIDI conversion")
            return None
        
        # Convert to audio using pretty_midi
        audio = midi_data.fluidsynth(fs=44100, sf2_path=working_soundfont)
        
        # Save to BytesIO buffer
        wav_buffer = io.BytesIO()
        sf.write(wav_buffer, audio, 44100, format="WAV")
        wav_buffer.seek(0)
        
        return wav_buffer.read()

    except Exception as e:
        st.warning(f"MIDI to audio conversion failed for {midi_path}: {e}")
        return None


# Load metadata with caching
@st.cache_data(show_spinner=False)
def load_midi_metadata():
    """Cache metadata loading to avoid repeated file reads."""
    meta_path = Path(BASE_DIR) / "data/midi/midi_meta.json"
    if not meta_path.exists():
        st.warning(f"Metadata file not found: {meta_path}")
        return []
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


# Matching logic (metadata-based)
def score_match(query, entry):
    """Compute similarity score between query and a MIDI entry."""
    q = query.lower()
    title = entry.get("title", "").lower()
    style = entry.get("style", "").lower()
    composer = entry.get("composer", "").lower()

    score = 0
    score += SequenceMatcher(None, q, title).ratio() * 0.5
    score += SequenceMatcher(None, q, style).ratio() * 0.3
    score += SequenceMatcher(None, q, composer).ratio() * 0.2
    if any(word in q for word in [style, composer]):
        score += 0.3
    return score

# Find relevant MIDI tracks
def find_relevant_midi(query, metadata, top_n=3, threshold=0.2):
    """Find top-N relevant MIDI tracks based on metadata."""
    if not metadata or not query:
        return []

    scored = []
    for entry in metadata:
        s = score_match(query, entry)
        if s > threshold:
            scored.append((entry, s))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [entry for entry, _ in scored[:top_n]]


# LLM re-ranking with caching
@st.cache_data(show_spinner=False)
def refine_with_llm_cached(query, candidates_json, _llm):
    """Ask LLM to re-rank candidate tracks with reasoning. Cached to avoid recomputation."""
    candidates = json.loads(candidates_json)
    
    if not candidates:
        return []

    candidates_text = "\n".join(
        [f"- {c['title']} ({c['style']}, {c['composer']})" for c in candidates]
    )
    prompt = [
        HumanMessage(
            content=(
                f"A student asked: '{query}'\n\n"
                f"Candidate jazz pieces:\n{candidates_text}\n\n"
                f"Choose the most relevant 3 and briefly explain why each fits."
            )
        )
    ]

    try:
        resp = _llm.invoke(prompt)
        content = resp.content.strip()
        items = re.findall(r"- (.*)", content)
        results = []
        for i, c in enumerate(candidates[:3]):
            reason = items[i] if i < len(items) else "Representative example"
            results.append((c, reason))
        return results
    except Exception as e:
        st.warning(f"LLM ranking failed: {e}")
        return [(c, "Representative example") for c in candidates[:3]]


# Main display
def display_listening_tab(query: str = None, llm=None, return_data=False):
    """
    Display or return full-length playable MIDI examples based on user question.
    If return_data=True → return list of {'title':..., 'url':...} for unified spinner rendering.
    """

    meta = load_midi_metadata()
    if not meta:
        if not return_data:
            st.info("No listening library is available yet.")
        return [] if return_data else None

    if not query:
        if not return_data:
            st.info("Ask a question in the main input box to explore related jazz examples.")
        return [] if return_data else None

    cache_key = f"listening_ranked_{hash(query)}"
    fallback_flag_key = f"{cache_key}_fallback"

    if cache_key not in st.session_state:
        with st.spinner("searching for songs..."):
            fallback_used = False
            matches = find_relevant_midi(query, meta, top_n=5)
            if not matches:
                fallback_used = True
                matches = meta[:3]

            if llm:
                candidates_json = json.dumps(matches)
                ranked = refine_with_llm_cached(query, candidates_json, llm)
            else:
                ranked = [(m, "Representative example") for m in matches]

            prepared_tracks = []
            for entry, reason in ranked[:3]:
                midi_filename = entry.get("filename")
                midi_path = Path(BASE_DIR) / "data/midi" / midi_filename if midi_filename else None

                audio_bytes = None
                if midi_path and midi_path.exists():
                    audio_bytes = midi_to_audio_bytes(midi_path)

                prepared_tracks.append(
                    {
                        "title": entry.get("title", "Untitled"),
                        "url": None if audio_bytes is None else audio_bytes,
                        "entry": entry,
                        "reason": reason,
                    }
                )

            st.session_state[cache_key] = prepared_tracks
            st.session_state[fallback_flag_key] = fallback_used

    tracks = st.session_state.get(cache_key, [])

    # if called in return mode
    if return_data:
        # return clean list of song data for unified spinner use
        return [
            {
                "title": t["entry"].get("title", "Untitled"),
                "url": t["url"],
            }
            for t in tracks
        ]

    # otherwise display interactively
    if not tracks:
        st.info("No tracks found for this topic yet.")
        return

    if st.session_state.get(fallback_flag_key):
        st.info("No direct matches found — sharing representative jazz selections instead.")

    for idx, track in enumerate(tracks):
        entry = track["entry"]
        reason = track["reason"]
        title = entry.get("title", "Untitled")

        with st.expander(f"🎵 {title}", expanded=(len(tracks) == 1)):
            st.caption(reason)
            st.write(
                f"**Tempo:** {entry.get('tempo', 'N/A')} BPM  |  "
                f"**Duration:** {entry.get('duration_sec', 'N/A')} s"
            )
            instruments = entry.get("instruments", [])
            if instruments:
                st.write(f"**Instruments:** {', '.join(instruments[:6])}")

            if track["url"]:
                st.audio(track["url"], format="audio/wav")
