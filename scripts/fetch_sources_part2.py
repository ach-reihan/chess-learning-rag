import re
import shutil
from pathlib import Path

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "ChessLearningAssistantRAG/1.0 (Academic Course Project)"
}
ACCESS_DATE = "2026-12-16"
DATA_DIR = Path("/content/chess-learning-rag/data")
DRIVE_GUIDE = Path("/content/drive/MyDrive/Chess Learning Assistant RAG/Guide")


def fetch_wikipedia_extract(title: str) -> str:
    api_url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
        "titles": title,
        "format": "json",
    }
    resp = requests.get(api_url, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    pages = resp.json()["query"]["pages"]
    page = next(iter(pages.values()))
    text = page.get("extract", "")

    cut_markers = [
        "== See also ==",
        "== Notes ==",
        "== References ==",
        "== External links ==",
        "== Further reading ==",
    ]
    for marker in cut_markers:
        if marker in text:
            text = text.split(marker, 1)[0]
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_gutenberg_chapters(html_path: str, wanted_prefixes: list[str], stop_prefixes: list[str]) -> str:
    html = Path(html_path).read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "lxml")

    for sel in ["script", "style", "#pg-header", "#pg-footer", ".pagenum", ".toc", "table"]:
        for tag in soup.select(sel):
            tag.decompose()

    body = soup.body or soup
    out_lines: list[str] = []
    capturing = False

    for el in body.find_all(["h1", "h2", "h3", "h4", "p", "blockquote"]):
        if el.name == "blockquote" and el.find("p"):
            continue
        txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if not txt:
            continue

        if el.name in {"h1", "h2", "h3"}:
            upper = txt.upper()
            if any(upper.startswith(p.upper()) for p in stop_prefixes):
                capturing = False
                continue
            if any(upper.startswith(p.upper()) for p in wanted_prefixes):
                capturing = True
                out_lines.append(f"\n## {txt}\n")
                continue

        if capturing:
            if el.name == "h4":
                out_lines.append(f"\n### {txt}\n")
            else:
                out_lines.append(txt)

    text = "\n\n".join(out_lines)
    text = re.sub(r"\[Pg\s*\d+\]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def ensure_gutenberg_cached(url: str, local_path: str):
    p = Path(local_path)
    if not p.exists():
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        p.write_text(resp.text, encoding="utf-8")


def build_middlegame():
    ensure_gutenberg_cached(
        "https://www.gutenberg.org/cache/epub/5614/pg5614-images.html",
        "/tmp/pg5614.html",
    )

    lasker_text = extract_gutenberg_chapters(
        html_path="/tmp/pg5614.html",
        wanted_prefixes=[
            "CHAPTER II ",
            "CHAPTER III ",
            "CHAPTER VI ",
        ],
        stop_prefixes=[
            "CHAPTER IV",
            "CHAPTER V",
            "PART II",
            "THE FULL PROJECT GUTENBERG",
        ],
    )

    tactic_titles = [
        ("Chess tactic", "https://en.wikipedia.org/wiki/Chess_tactic"),
        ("Fork (chess)", "https://en.wikipedia.org/wiki/Fork_(chess)"),
        ("Pin (chess)", "https://en.wikipedia.org/wiki/Pin_(chess)"),
        ("Skewer (chess)", "https://en.wikipedia.org/wiki/Skewer_(chess)"),
        ("Discovered attack", "https://en.wikipedia.org/wiki/Discovered_attack"),
    ]
    tactic_sections = []
    for title, url in tactic_titles:
        extract = fetch_wikipedia_extract(title)
        tactic_sections.append(f"### {title}\nSource: {url}\n\n{extract}")

    content = (
        "# Chess Middlegame: Strategy, Pawn Structure, and Tactics\n"
        "# Source 1: Edward Lasker, Chess Strategy (Project Gutenberg #5614, Chapters II, III, VI)\n"
        "#           https://www.gutenberg.org/ebooks/5614\n"
        "#           Note: Classical book examples use descriptive notation.\n"
        "# Source 2: Wikipedia Chess Tactics Articles (Algebraic notation)\n"
        f"# Accessed: {ACCESS_DATE}\n\n"
        "========================================\n"
        "PART 1: TACTICS & COMBINATIONS (WIKIPEDIA)\n"
        "========================================\n\n"
        + "\n\n---\n\n".join(tactic_sections)
        + "\n\n========================================\n"
        "PART 2: STRATEGY & MIDDLEGAME (EDWARD LASKER)\n"
        "========================================\n\n"
        + lasker_text
        + "\n"
    )
    out_path = DATA_DIR / "middlegame.txt"
    out_path.write_text(content, encoding="utf-8")
    print(f"[OK] middlegame.txt -> {out_path.stat().st_size} bytes")


def build_endgame():
    ensure_gutenberg_cached(
        "https://www.gutenberg.org/cache/epub/33870/pg33870-images.html",
        "/tmp/pg33870.html",
    )

    capablanca_text = extract_gutenberg_chapters(
        html_path="/tmp/pg33870.html",
        wanted_prefixes=[
            "CHAPTER I",
            "CHAPTER II",
            "CHAPTER V",
        ],
        stop_prefixes=[
            "CHAPTER III",
            "CHAPTER IV",
            "CHAPTER VI",
            "PART II",
            "THE FULL PROJECT GUTENBERG",
        ],
    )

    lucena = fetch_wikipedia_extract("Lucena position")
    philidor = fetch_wikipedia_extract("Philidor position")

    content = (
        "# Chess Endgame: Basic Checkmates, Pawn Endings, and Rook Endings\n"
        "# Source 1: Jose R. Capablanca, Chess Fundamentals (Project Gutenberg #33870, Chapters I, II, V)\n"
        "#           https://www.gutenberg.org/ebooks/33870\n"
        "#           Note: Classical book examples use descriptive notation.\n"
        "# Source 2: Wikipedia - Lucena position & Philidor position (Algebraic notation)\n"
        "#           https://en.wikipedia.org/wiki/Lucena_position\n"
        "#           https://en.wikipedia.org/wiki/Philidor_position\n"
        f"# Accessed: {ACCESS_DATE}\n\n"
        "========================================\n"
        "PART 1: ESSENTIAL ROOK ENDGAMES (WIKIPEDIA)\n"
        "========================================\n\n"
        "### Lucena Position\n"
        "Source: https://en.wikipedia.org/wiki/Lucena_position\n\n"
        f"{lucena}\n\n---\n\n"
        "### Philidor Position\n"
        "Source: https://en.wikipedia.org/wiki/Philidor_position\n\n"
        f"{philidor}\n\n"
        "========================================\n"
        "PART 2: ENDGAME FUNDAMENTALS (CAPABLANCA)\n"
        "========================================\n\n"
        + capablanca_text
        + "\n"
    )
    out_path = DATA_DIR / "endgame.txt"
    out_path.write_text(content, encoding="utf-8")
    print(f"[OK] endgame.txt -> {out_path.stat().st_size} bytes")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    build_middlegame()
    build_endgame()

    # Sync to Google Drive Guide/
    DRIVE_GUIDE.mkdir(parents=True, exist_ok=True)
    for fname in ["middlegame.txt", "endgame.txt"]:
        shutil.copy2(DATA_DIR / fname, DRIVE_GUIDE / fname)

    # Remove sample shinchan.txt from data/ so only chess knowledge remains
    shinchan = DATA_DIR / "shinchan.txt"
    if shinchan.exists():
        shinchan.unlink()
        print("[OK] Removed data/shinchan.txt")

    print("\n=== FINAL DATA FOLDER CONTENTS ===")
    for p in sorted(DATA_DIR.glob("*.txt")):
        print(f"  - {p.name:26s} {p.stat().st_size:>8d} bytes")


if __name__ == "__main__":
    main()
