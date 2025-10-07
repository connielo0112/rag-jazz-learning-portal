import os, sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(project_root, "src"))

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from pymilvus import MilvusClient
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
import matplotlib.pyplot as plt
import seaborn as sns
from helper.config import EMBEDDING_MODEL, LLM_MODEL, LLM_TEMPERATURE
from pipeline.rag_pipeline import rag_answer


# manual initialization
DB_PATH = os.path.join(project_root, "jazz_plp.db")
print(f"connecting to local milvus lite DB at: {DB_PATH}")
client = MilvusClient(DB_PATH)
embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)

# 1. Evaluation Samples - Mapped to 7 Learning Questions
samples = [
    # Q1: What - Defining characteristics (Remember/Understand - Basic)
    {
        "question": "What are the defining musical characteristics that make jazz distinct from other genres?",
        "ground_truth": (
            "Jazz stands out from other genres through its emphasis on improvisation, where musicians create music spontaneously. Other key characteristics include syncopated rhythms and a characteristic swing feel, creating energetic, uneven beats. Complex harmonies, such as extended chords and blue notes, along with call-and-response patterns, are also integral to the genre's unique sound. "
        ),
        "question_type": "What",
        "bloom_level": "Understand",
        "difficulty": "basic",
        "learning_objective": "Understand jazz's core musical elements"
    },
    
    # Q2: How - Improvisation construction (Apply - Intermediate)
    {
        "question": "How do jazz musicians construct improvisations over chord progressions?",
        "ground_truth": (
            "Jazz musicians construct improvisations by applying the chord-scale system to navigate the harmony, using scales and arpeggios to outline chords and creating musical phrases and language over longer periods to develop melodic ideas. They focus on connecting chords through melodic motion, developing musical statements and answers with rhythmic motifs, and internalizing the sound and feel of chord qualities to build more coherent and expressive solos. "
        ),
        "question_type": "How",
        "bloom_level": "Apply",
        "difficulty": "intermediate",
        "learning_objective": "Apply improvisation techniques to chord progressions"
    },
    
    # Q3: Why - Chord extensions (Analyze - Intermediate)
    {
        "question": "Why did chord extensions and altered harmonies become central to modern jazz?",
        "ground_truth": (
            "Chord extensions and altered harmonies became central to modern jazz to create richer, more complex, and expressive sounds, providing a wider palette for harmonic color, tension, and emotional impact in improvisation and composition. These advanced chord types expanded beyond basic triads and seventh chords to add notes like ninths, elevenths, and thirteenths (extensions) or to introduce dissonance and drama through sharp or flat fifths and ninths (altered chords), significantly increasing the harmonic depth and possibilities available to jazz musicians. "
        ),
        "question_type": "Why",
        "bloom_level": "Analyze",
        "difficulty": "intermediate",
        "learning_objective": "Analyze harmonic evolution in jazz history"
    },
    
    # Q4: Who - Key figures (Remember - Basic)
    {
        "question": "Who were the key figures who shaped bebop and modal jazz theory?",
        "ground_truth": (
            "Key figures in bebop included saxophonist Charlie Parker, trumpeter Dizzy Gillespie, pianist Thelonious Monk, and drummer Kenny Clarke, who developed rapid tempos and complex harmonies. For modal jazz, trumpeter Miles Davis and saxophonist John Coltrane were crucial, popularizing the style by emphasizing improvisation over melodic modes rather than complex chord changes, with Davis's album Kind of Blue and Coltrane's A Love Supreme being prime examples. "
        ),
        "question_type": "Who",
        "bloom_level": "Remember",
        "difficulty": "basic",
        "learning_objective": "Remember key innovators in jazz history"
    },
    
    # Q5: When - Historical shift (Understand - Intermediate)
    {
        "question": "When did jazz shift from swing to modern jazz, and what theoretical changes accompanied it?",
        "ground_truth": (
            "Jazz shifted from the big-band-driven Swing era to Modern Jazz, specifically Bebop, in the 1940s as musicians sought technical and artistic complexity away from the dance-focused, commercially successful swing music. Key theoretical shifts included faster tempos, complex harmonies and melodies, smaller ensembles, and improvisation focused on challenging instrumental skill and artistic expression rather than danceability. "
        ),
        "question_type": "When",
        "bloom_level": "Understand",
        "difficulty": "intermediate",
        "learning_objective": "Understand historical evolution of jazz styles"
    },
    
    # Q6: Where - Cross-influences (Analyze - Advanced)
    {
        "question": "Where can we observe cross-influences between jazz and classical harmony?",
        "ground_truth": (
            "Cross-influences between jazz and classical harmony are found in Third Stream music, where jazz and classical elements are fused, and in works by George Gershwin like Rhapsody in Blue. We can also observe this in jazz musicians adapting classical works, such as jazz trios performing Chopin's Prelude in E-Minor, and in composers borrowing jazz idioms, like Billy Strayhorn's use of minor third modulations, a technique also used by Bartok and Coltrane. "
        ),
        "question_type": "Where",
        "bloom_level": "Analyze",
        "difficulty": "advanced",
        "learning_objective": "Analyze cross-genre harmonic influences"
    },
    
    # Q7: How - Application/Creation (Create - Advanced)
    {
        "question": "How can I apply jazz reharmonization techniques to compose new material?",
        "ground_truth": (
            "To apply jazz reharmonization to compose new material, first, understand the original melody and chords of a song, then experiment with chord substitutions like the related II-V and tritone substitution to increase harmonic complexity, use modal interchange to alter the mood, and incorporate chord extensions and alterations (like adding 9ths or 13ths) to create more sophisticated harmonies. Finally, practice creating new bass lines and listen to different versions of tunes for inspiration to develop your own unique harmonic language. "
        ),
        "question_type": "How",
        "bloom_level": "Create",
        "difficulty": "advanced",
        "learning_objective": "Create original compositions using jazz harmony"
    },
]

# 2. Generate answers for both modes
print("=" * 70)
print("GENERATING RAG RESPONSES FOR 7 LEARNING QUESTIONS")
print("=" * 70)

for i, s in enumerate(samples, 1):
    print(f"\n[{i}/7] Question Type: {s['question_type']} | Bloom: {s['bloom_level']} | Difficulty: {s['difficulty']}")
    print(f"Question: {s['question'][:80]}...")
    
    # Normal RAG
    print("  → Running Normal RAG...")
    try:
        ans_normal, _, ctx_normal = rag_answer(s["question"], client, embeddings, llm, reasoned=False)
        s["response_normal"] = ans_normal
        s["contexts_normal"] = ctx_normal
        print(f"     ✓ Generated (length: {len(ans_normal)} chars)")
    except Exception as e:
        print(f"     ✗ Failed: {e}")
        s["response_normal"], s["contexts_normal"] = "", []

    # Reasoned RAG
    print("  → Running Reasoned RAG...")
    try:
        ans_reasoned, _, ctx_reasoned = rag_answer(s["question"], client, embeddings, llm, reasoned=True)
        s["response_reasoned"] = ans_reasoned
        s["contexts_reasoned"] = ctx_reasoned
        print(f"     ✓ Generated (length: {len(ans_reasoned)} chars)")
    except Exception as e:
        print(f"     ✗ Failed: {e}")
        s["response_reasoned"], s["contexts_reasoned"] = "", []


# 3. Prepare two datasets for RAGAs evaluation
dataset_normal = Dataset.from_list(
    [
        {
            "question": s["question"], 
            "ground_truth": s["ground_truth"], 
            "answer": s["response_normal"], 
            "contexts": s["contexts_normal"]
        }
        for s in samples
    ]
)

dataset_reasoned = Dataset.from_list(
    [
        {
            "question": s["question"], 
            "ground_truth": s["ground_truth"], 
            "answer": s["response_reasoned"], 
            "contexts": s["contexts_reasoned"]
        }
        for s in samples
    ]
)


# 4. Evaluate with RAGAs
print("\n" + "=" * 70)
print("EVALUATING WITH RAGAS METRICS")
print("=" * 70)

print("\n[1/2] Evaluating NORMAL RAG...")
results_normal = evaluate(
    dataset=dataset_normal,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
)
df_normal = results_normal.to_pandas()
df_normal["mode"] = "normal"

# Add metadata
for i, s in enumerate(samples):
    df_normal.loc[i, "question_type"] = s["question_type"]
    df_normal.loc[i, "bloom_level"] = s["bloom_level"]
    df_normal.loc[i, "difficulty"] = s["difficulty"]
    df_normal.loc[i, "learning_objective"] = s["learning_objective"]

print("\n[2/2] Evaluating REASONED RAG (Chain-of-Thought)...")
results_reasoned = evaluate(
    dataset=dataset_reasoned,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
)
df_reasoned = results_reasoned.to_pandas()
df_reasoned["mode"] = "reasoned"

# Add metadata
for i, s in enumerate(samples):
    df_reasoned.loc[i, "question_type"] = s["question_type"]
    df_reasoned.loc[i, "bloom_level"] = s["bloom_level"]
    df_reasoned.loc[i, "difficulty"] = s["difficulty"]
    df_reasoned.loc[i, "learning_objective"] = s["learning_objective"]



# 5. Combine + Save
df_all = pd.concat([df_normal, df_reasoned], ignore_index=True)

eval_dir = os.path.join(project_root, "data", "evaluation")
os.makedirs(eval_dir, exist_ok=True)
output_path = os.path.join(eval_dir, "ragas_log.csv")

df_all.to_csv(output_path, index=False)
print(f"\n✓ Saved detailed results to: {output_path}")


# 6. Summary Statistics
print("\n" + "=" * 70)
print("SUMMARY ANALYSIS")
print("=" * 70)

# Overall comparison
summary_overall = df_all.groupby("mode")[["faithfulness", "answer_relevancy", "context_precision", "context_recall"]].mean().round(3)
print("\n1. Overall Metrics Comparison (Normal vs Reasoned):")
print(summary_overall)
summary_overall.to_csv(os.path.join(eval_dir, "ragas_summary_overall.csv"))

# By Bloom's level
summary_bloom = df_all.groupby(["bloom_level", "mode"])[["faithfulness", "answer_relevancy"]].mean().round(3)
print("\n2. Performance by Bloom's Taxonomy Level:")
print(summary_bloom)
summary_bloom.to_csv(os.path.join(eval_dir, "ragas_summary_bloom.csv"))

# By difficulty
summary_difficulty = df_all.groupby(["difficulty", "mode"])[["faithfulness", "answer_relevancy"]].mean().round(3)
print("\n3. Performance by Question Difficulty:")
print(summary_difficulty)
summary_difficulty.to_csv(os.path.join(eval_dir, "ragas_summary_difficulty.csv"))

# By question type
summary_type = df_all.groupby(["question_type", "mode"])[["faithfulness", "answer_relevancy"]].mean().round(3)
print("\n4. Performance by Question Type (What/Why/How/etc.):")
print(summary_type)


# 7. Visualizations
print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Overall comparison
summary_overall.T.plot(kind='bar', ax=axes[0, 0], color=['#3498db', '#e74c3c'])
axes[0, 0].set_title('Overall: Normal vs Reasoned RAG', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('Score')
axes[0, 0].set_xlabel('Metric')
axes[0, 0].legend(title='Mode')
axes[0, 0].set_xticklabels(axes[0, 0].get_xticklabels(), rotation=45, ha='right')
axes[0, 0].set_ylim(0, 1)

# Plot 2: By Bloom's level
bloom_pivot = summary_bloom.reset_index().pivot(index='bloom_level', columns='mode', values='answer_relevancy')
bloom_order = ['Remember', 'Understand', 'Apply', 'Analyze', 'Create']
bloom_pivot = bloom_pivot.reindex([b for b in bloom_order if b in bloom_pivot.index])
bloom_pivot.plot(kind='bar', ax=axes[0, 1], color=['#3498db', '#e74c3c'])
axes[0, 1].set_title("Answer Relevancy by Bloom's Level", fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('Answer Relevancy Score')
axes[0, 1].set_xlabel("Bloom's Taxonomy Level")
axes[0, 1].legend(title='Mode')
axes[0, 1].set_xticklabels(axes[0, 1].get_xticklabels(), rotation=45, ha='right')
axes[0, 1].set_ylim(0, 1)

# Plot 3: By difficulty
difficulty_pivot = summary_difficulty.reset_index().pivot(index='difficulty', columns='mode', values='faithfulness')
difficulty_order = ['basic', 'intermediate', 'advanced']
difficulty_pivot = difficulty_pivot.reindex(difficulty_order)
difficulty_pivot.plot(kind='bar', ax=axes[1, 0], color=['#3498db', '#e74c3c'])
axes[1, 0].set_title('Faithfulness by Difficulty Level', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Faithfulness Score')
axes[1, 0].set_xlabel('Difficulty')
axes[1, 0].legend(title='Mode')
axes[1, 0].set_xticklabels(axes[1, 0].get_xticklabels(), rotation=0)
axes[1, 0].set_ylim(0, 1)

# Plot 4: Heatmap of all metrics
heatmap_data = df_all.groupby('mode')[['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']].mean()
sns.heatmap(heatmap_data.T, annot=True, fmt='.3f', cmap='RdYlGn', ax=axes[1, 1], 
            vmin=0, vmax=1, cbar_kws={'label': 'Score'})
axes[1, 1].set_title('Metric Heatmap: Normal vs Reasoned', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Mode')
axes[1, 1].set_ylabel('Metric')

plt.tight_layout()
viz_path = os.path.join(eval_dir, "ragas_analysis_visualizations.png")
plt.savefig(viz_path, dpi=300, bbox_inches='tight')
print(f"✓ Saved visualizations to: {viz_path}")


# 8. Key Insights Report
print("\n" + "=" * 70)
print("KEY INSIGHTS")
print("=" * 70)

# Calculate improvements
improvements = {}
for metric in ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']:
    normal_score = summary_overall.loc['normal', metric]
    reasoned_score = summary_overall.loc['reasoned', metric]
    improvement = ((reasoned_score - normal_score) / normal_score) * 100
    improvements[metric] = improvement

print("\nReasoned RAG vs Normal RAG:")
for metric, imp in improvements.items():
    symbol = "↑" if imp > 0 else "↓"
    print(f"  • {metric.replace('_', ' ').title()}: {imp:+.1f}% {symbol}")

# Best performing question type
best_type_normal = df_normal.groupby('question_type')['answer_relevancy'].mean().idxmax()
best_type_reasoned = df_reasoned.groupby('question_type')['answer_relevancy'].mean().idxmax()
print(f"\nBest question type:")
print(f"  • Normal RAG: '{best_type_normal}' questions")
print(f"  • Reasoned RAG: '{best_type_reasoned}' questions")

# Difficulty analysis
print(f"\nDifficulty impact:")
for diff in ['basic', 'intermediate', 'advanced']:
    normal_avg = df_normal[df_normal['difficulty'] == diff]['faithfulness'].mean()
    reasoned_avg = df_reasoned[df_reasoned['difficulty'] == diff]['faithfulness'].mean()
    print(f"  • {diff.title()}: Normal={normal_avg:.3f}, Reasoned={reasoned_avg:.3f}")

print("\n" + "=" * 70)
print("EVALUATION COMPLETE!")
print(f"Results saved in: {eval_dir}")
print("=" * 70)