import requests
from bs4 import BeautifulSoup
import re, os

def clean_text(text):
    # remove citations like [1]
    text = re.sub(r'\[\d+\]', '', text) 
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def scrape_wikipedia_sections(title, save_dir="../data/corpus"):
    os.makedirs(save_dir, exist_ok=True)
    url = f"https://en.wikipedia.org/wiki/{title}"
    headers = {"User-Agent": "Mozilla/5.0"}
    
    res = requests.get(url, headers=headers, timeout=10)
    res.raise_for_status()
    soup = BeautifulSoup(res.text, "html.parser")

    content = soup.select_one("div#mw-content-text")
    if not content:
        print("Could not find main article content.")
        return

    # remove irrelevant tags
    for tag in content.select("table, div.navbox, div.reflist, sup.reference, style, script"):
        tag.decompose()

    sections = content.find_all("h2")
    if not sections:
        print("No sections found — layout may differ.")
        return

    saved_count = 0
    print(f"Found {len(sections)} sections in {title}.")

    for h2 in sections:
        title_text = re.sub(r'\[.*?\]', '', h2.get_text(strip=True))
        safe_name = re.sub(r'[^\w\-]+', '_', title_text)
        file_name = f"wiki-{title.lower()}-{safe_name.lower()}.txt"
        file_path = os.path.join(save_dir, file_name)

        # collect text after h2 (including nested divs)
        paragraphs = []
        for sib in h2.find_all_next():
            if sib.name == "h2":
                break
            # collect text from <p> even if inside <div>
            if sib.find_all("p"):
                for p in sib.find_all("p"):
                    paragraphs.append(p.get_text(" ", strip=True))
            elif sib.name in ["p", "ul", "ol"]:
                paragraphs.append(sib.get_text(" ", strip=True))

        text = clean_text(" ".join(paragraphs))
        if len(text) < 150:
            continue  # skip empty ones

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(text)
        saved_count += 1
        print(f"Saved: {file_name} ({len(text)} chars)")

    print(f"\nExtracted {saved_count} sections to {save_dir}/")

# Example:
scrape_wikipedia_sections("Jazz")