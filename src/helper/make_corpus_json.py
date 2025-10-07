import os, json, re

CORPUS_DIR = "../data/corpus"
OUTPUT_PATH = os.path.join(CORPUS_DIR, "jazz_corpus.json")

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def build_json_corpus():
    docs = []
    for fname in os.listdir(CORPUS_DIR):
        if not fname.endswith(".txt"):
            continue

        fpath = os.path.join(CORPUS_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            text = clean_text(f.read())

        if len(text) < 200:
            continue

        # infer source automatically
        if fname.startswith("wiki_"):
            source = "Wikipedia"
            source_url = "https://en.wikipedia.org/wiki/Jazz"
        else:
            source = "The Jazz Piano Site"
            source_url = "https://www.thejazzpianosite.com/jazz-piano-lessons/"

        docs.append({
            "id": fname.replace(".txt", ""),
            "title": fname.replace(".txt", "").replace("_", " ").title(),
            "source": source,
            "source_url": source_url,
            "text": text
        })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(docs)} documents → {OUTPUT_PATH}")

if __name__ == "__main__":
    build_json_corpus()