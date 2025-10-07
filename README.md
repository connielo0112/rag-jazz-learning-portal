# Music Architect – Jazz Personal Learning Portal (PLP)

**Author:** Hsin Tung Lo (Connie)  
**Institution:** Carnegie Mellon University – Heinz College  
**Type:** Academic MVP / RAG Learning Application  

---

## Overview

Music Architect is an AI-powered Personal Learning Portal (PLP) designed to help learners understand jazz theory, history, and style through a combination of Retrieval-Augmented Generation (RAG), audio examples, and interactive quizzes.

The system integrates text, sound, and reasoning to create an immersive and multimodal learning experience. Users can explore jazz theory (via RAG Q&A), listen to MIDI-based performances, and reinforce understanding with dynamically generated quizzes — all inside a Streamlit web interface.

---

## Learning Goals

1. What are the defining musical characteristics that make jazz distinct from other genres?
2. How do jazz musicians construct improvisations over chord progressions?
3. Why did chord extensions and altered harmonies become central to modern jazz?
4. Who were the key figures who shaped bebop and modal jazz theory?
5. When did jazz shift from swing to modern jazz, and what theoretical changes accompanied it?
6. Where can we observe cross-influences between jazz and classical harmony (e.g., in Gershwin or Brubeck)?
7. How can I apply jazz reharmonization techniques to compose new material?

## Learning Objectives (Bloom's Taxonomy)

1. **Understand** the harmonic and rhythmic foundations of jazz music.
2. **Analyze** a jazz piece to identify chord progressions and modal structures.
3. **Apply** improvisation scales and chord substitutions in new compositions.
4. **Evaluate** stylistic differences between swing, bebop, and modal jazz.
5. **Create** an original 8-bar jazz progression demonstrating learned techniques.

---

## Core Features

| Module | Description | Key Technologies |
|--------|-------------|------------------|
| **Theory (RAG Q&A)** | Ask open-ended questions (e.g., "What is modal jazz?"). The system retrieves relevant documents and generates a grounded, cited explanation. | LangChain, OpenAI API, Milvus, HyDE, Chain-of-Thought |
| **Listening** | Finds relevant jazz MIDI tracks and converts them to playable audio in real-time. | PrettyMIDI, SoundFile, FluidSynth, SequenceMatcher, LLM re-ranking |
| **Quiz** | Generates interactive quizzes (Multiple Choice, Matching) to reinforce learning. | ChatOpenAI, Streamlit, JSON, Session State |
| **Evaluation** | Evaluates factuality and quality of RAG responses using RAGAs metrics. | datasets, ragas, pandas |
| **Recommendation & Feedback** | Suggests follow-up questions and collects learner feedback. | LangChain, Milvus, Streamlit, CSV |

---

## Tech Stack

### AI / NLP

- **Retrieval-Augmented Generation (RAG)**
- **LangChain** (OpenAIEmbeddings, ChatOpenAI)
- **HyDE** (Hypothetical Document Embeddings)
- **Chain-of-Thought** (Reasoning Mode)
- **RAGAs Evaluation** (faithfulness, relevancy, context precision/recall)

### Database / Search

- **Milvus Vector Database** (HNSW + cosine similarity)
- JSON-based data pipelines for corpus and metadata indexing

### Web Framework

- **Streamlit** (multi-tab UI, caching, and session handling)

### Data Engineering

- **BeautifulSoup & Requests** for web scraping (Wikipedia, Jazz Piano Site)
- **PrettyMIDI & SoundFile** for MIDI analysis and audio conversion
- Python standard libraries: os, json, re, difflib, pandas

---

## Project Structure

```
music-architect/
│
├── data/
│   ├── corpus/                  # Text corpus (Wikipedia + Jazz Piano Site)
│   ├── midi/                    # Jazz MIDI files + metadata
│   ├── evaluation/              # RAGAs results, logs
│   └── feedback/                # evaluation results
│
├── src/
│   ├── pipeline/                # RAG pipeline, loaders, recommendation
│   ├── interface/               # Streamlit app
│   ├── evaluation/              # Evaluation scripts
│   ├── modules/                 # Audio search & Quiz generation
│   └── helper/                  # Config and data pre-procession
│
├── reports/                     # Final report & screenshots
├── README.md
└── requirements.txt
```

---

## Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare environment variables

Create a `.env` file with your OpenAI API key:

```
OPENAI_API_KEY=your_api_key_here
```

### 3. Load corpus and build database

```bash
python src/pipeline/loaders.py
```

### 4. Run Streamlit app

```bash
streamlit run src/interface/app.py
```
Once started, open the URL displayed in the terminal (usually http://localhost:8501
) to access the app.

---

## Data Sources
All data are used for educational and non-commercial purposes.
- **Wikipedia:** https://en.wikipedia.org/wiki/Jazz
- **The Jazz Piano Site:** https://www.thejazzpianosite.com/jazz-piano-lessons/
- **MidKar Jazz MIDI Library:** https://midkar.com/Jazz/Jazz.html
- **SoundFont:** `~/.fluidsynth/FluidR3_GM.sf2` or `~/.fluidsynth/default_sound_font.sf2`

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Faithfulness** | Measures factual alignment with retrieved text |
| **Answer Relevancy** | Checks whether the answer matches user intent |
| **Context Precision** | Evaluates whether retrieved context is relevant |
| **Context Recall** | Evaluates whether sufficient evidence is used |

Results are logged in `data/evaluation`.

The reasoning mode enhanced comprehension and synthesis for complex or analytical jazz questions but reduced factual precision for simple recall-based queries. This trade-off reflects that step-by-step reasoning improves interpretive depth at a small cost to grounding accuracy.

---

## Learning Takeaways

- Built a full RAG pipeline from data ingestion to evaluation
- Implemented semantic retrieval using Milvus + OpenAI embeddings
- Developed multimodal learning experience combining text and audio
- Used LangChain, RAGAs, and Streamlit to integrate research-level AI and UI design
- Gained hands-on experience in web scraping, vector search, MIDI processing, and interactive UI development

---

## AI Usage

Throughout the development of this project, AI tools were used responsibly and transparently to assist in both programming and writing tasks. The following summarizes how they contributed:

- **Google Gemini:** Used for initial project structure planning, feature breakdown, and workplan drafting.
- **OpenAI Codex:** Assisted in coding logic for listening and quiz modules, including metadata matching, MIDI conversion to audio, quiz generation, and Streamlit UI integration.
- **ChatGPT:** Used for debugging Streamlit session handling, refining code efficiency, and improving English grammar and report polish.