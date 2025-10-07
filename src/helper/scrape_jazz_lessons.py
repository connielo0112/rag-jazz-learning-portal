import requests
from bs4 import BeautifulSoup
import os
import re
import time

BASE_URL = "https://www.thejazzpianosite.com/jazz-piano-lessons/"
SAVE_DIR = "../data/corpus"
os.makedirs(SAVE_DIR, exist_ok=True)

# Headers
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWaaebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/140.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,"
              "image/avif,image/webp,image/apng,*/*;q=0.8,"
              "application/signed-exchange;v=b3;q=0.7",
    "Accept-Language": "en-US,en;q=0.9,zh-TW;q=0.8,zh;q=0.7,ko;q=0.6",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "sec-ch-ua": '"Chromium";v="140", "Not=A?Brand";v="24", "Google Chrome";v="140"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"macOS"',
}

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def get_soup(url, retries=2):
    for attempt in range(retries):
        res = requests.get(url, headers=HEADERS, timeout=15)
        if res.status_code == 406 and attempt < retries - 1:
            print(f"Retrying {url} (406)...")
            time.sleep(2)
            continue
        res.raise_for_status()
        return BeautifulSoup(res.text, "html.parser")
    raise Exception(f"Failed to load {url} after {retries} attempts")

def scrape_page(url):
    try:
        soup = get_soup(url)
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.decompose()
        text = clean_text(soup.get_text(separator=" "))
        return text
    except Exception as e:
        print(f"Failed to scrape {url}: {e}")
        return ""

def scrape_all_tables():
    soup = get_soup(BASE_URL)
    tables = soup.select("table[id^='tablepress-']")
    print(f"Found {len(tables)} tables")

    all_links = set()
    for t in tables:
        links = [a["href"] for a in t.select("a[href*='thejazzpianosite.com/jazz-piano-lessons/']")]
        all_links.update(links)

    print(f"Total unique lesson links: {len(all_links)}")
    return sorted(all_links)

def main():
    links = scrape_all_tables()
    for link in links:
        title = link.rstrip("/").split("/")[-1]
        fname = re.sub(r"[^\w\-]+", "_", title.lower()) + ".txt"
        path = os.path.join(SAVE_DIR, fname)

        if os.path.exists(path):
            print(f"Already saved: {fname}")
            continue

        text = scrape_page(link)
        if len(text) > 500:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"Saved: {fname}")
        else:
            print(f"Skipped (too short): {link}")
        time.sleep(1)

    print("All JazzPianoSite lessons saved to data/corpus/")

if __name__ == "__main__":
    main()
