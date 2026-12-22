import re
import shutil
import time
from pathlib import Path

import requests

HEADERS = {
    "User-Agent": "ChessLearningAssistantRAG/2.0 (https://github.com/ach-reihan/chess-learning-rag; student project)"
}
ACCESS_DATE = "2026-12-22"

SRC_DATA_DIR = Path("/content/chess-learning-rag/data")
UAS_DATA_DIR = Path("/content/chess-learning-rag/data_uas")
DRIVE_UAS_DIR = Path("/content/drive/MyDrive/Chess Learning Assistant RAG/Data_UAS")

CUT_MARKERS = [
    "== See also ==",
    "== Notes ==",
    "== References ==",
    "== External links ==",
    "== Further reading ==",
    "== Bibliography ==",
]


def fetch_wiki(title: str, max_retries: int = 5) -> str:
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
        "titles": title,
        "format": "json",
    }
    delay = 5.0
    for attempt in range(1, max_retries + 1):
        resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else delay
            print(f"    [429] Rate limited on '{title}' (attempt {attempt}/{max_retries}), waiting {wait_s:.0f}s...")
            time.sleep(wait_s)
            delay = min(delay * 2, 60.0)
            continue
        resp.raise_for_status()
        pages = resp.json()["query"]["pages"]
        page = next(iter(pages.values()))
        text = page.get("extract", "")
        if not text:
            print(f"  [WARN] Empty extract for '{title}'")
            return ""
        for marker in CUT_MARKERS:
            if marker in text:
                text = text.split(marker, 1)[0]
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        time.sleep(2.0)  # polite pause to avoid Wikipedia 429
        return text
    raise RuntimeError(f"Failed to fetch Wikipedia article '{title}' after {max_retries} retries.")


def build_group_file(out_name: str, header_title: str, topics: list[tuple[str, str]], extra_prefix: str = ""):
    out_path = UAS_DATA_DIR / out_name
    if out_path.exists() and out_path.stat().st_size > 1000:
        print(f"[SKIP] {out_name:34s} already exists ({out_path.stat().st_size:>8d} bytes)")
        return

    sections = []
    if extra_prefix.strip():
        sections.append(extra_prefix.strip())

    sources = []
    for title, url in topics:
        print(f"  Fetching: {title}")
        extract = fetch_wiki(title)
        if extract:
            sections.append(f"## {title}\nSource: {url}\n\n{extract}")
            sources.append(url)

    header = (
        f"# {header_title}\n"
        f"# Accessed: {ACCESS_DATE}\n"
        f"# Source count: {len(sources)}\n\n"
    )
    out_path.write_text(header + "\n\n---\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"[OK] {out_name:34s} -> {out_path.stat().st_size:>8d} bytes")


def main():
    UAS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy the 8 verified base files from data/ (keep data/ untouched for Tugas reproducibility)
    for src_file in sorted(SRC_DATA_DIR.glob("*.txt")):
        dst = UAS_DATA_DIR / src_file.name
        if not dst.exists():
            shutil.copy2(src_file, dst)
    print(f"[OK] Base files ready in data_uas/")

    # 2. World Chess Championship Matches 2023-2026
    build_group_file(
        out_name="champions_matches_2023_2026.txt",
        header_title="World Chess Championship Matches (2023-2026)",
        topics=[
            ("World Chess Championship 2023", "https://en.wikipedia.org/wiki/World_Chess_Championship_2023"),
            ("World Chess Championship 2024", "https://en.wikipedia.org/wiki/World_Chess_Championship_2024"),
            ("World Chess Championship 2026", "https://en.wikipedia.org/wiki/World_Chess_Championship_2026"),
        ],
    )

    # 3. Chess Glossary & FIDE Terminology Synonym Bridge
    fide_synonyms = """## FIDE Laws & Common Chess Terminology Synonyms
- Threefold repetition = Same position occurring three times (FIDE Laws Article 9.2): allows a player to claim a draw.
- Fivefold repetition = Same position occurring five times (FIDE Laws Article 9.6.1): results in an automatic draw.
- Fifty-move rule = 50 consecutive moves by each player without a pawn move or capture (FIDE Laws Article 9.3): allows a player to claim a draw.
- Seventy-five-move rule = 75 consecutive moves by each player without a pawn move or capture (FIDE Laws Article 9.6.2): results in an automatic draw.
- J'adoube = I adjust (FIDE Laws Article 4.2.1): announced before adjusting a piece without triggering the touch-move rule.
- Touch-move rule = A player who deliberately touches a piece must move or capture it if legal (FIDE Laws Article 4.3).
- Castling = Kingside castling (O-O / short castling) or Queenside castling (O-O-O / long castling).
- En passant = Capture in passing, legal only on the move immediately after an opposing pawn advances two squares from its starting square (FIDE Laws Article 3.7.3).
- Stalemate = Player to move has no legal move and the king is not in check; the game is drawn (FIDE Laws Article 5.2.1)."""

    build_group_file(
        out_name="glossary_terms.txt",
        header_title="Chess Glossary and Terminology Synonyms",
        topics=[
            ("Glossary of chess", "https://en.wikipedia.org/wiki/Glossary_of_chess"),
        ],
        extra_prefix=fide_synonyms,
    )

    # 4. Extended Openings (theory & plans matching repertoire)
    build_group_file(
        out_name="openings_extended.txt",
        header_title="Extended Chess Opening Theory and Ideas",
        topics=[
            ("Caro-Kann Defense", "https://en.wikipedia.org/wiki/Caro-Kann_Defense"),
            ("Slav Defense", "https://en.wikipedia.org/wiki/Slav_Defense"),
            ("King's Indian Defense", "https://en.wikipedia.org/wiki/King%27s_Indian_Defense"),
            ("Nimzo-Indian Defense", "https://en.wikipedia.org/wiki/Nimzo-Indian_Defense"),
            ("English Opening", "https://en.wikipedia.org/wiki/English_Opening"),
            ("Dutch Defense", "https://en.wikipedia.org/wiki/Dutch_Defense"),
        ],
    )

    # 5. Extended Tactics & Strategy
    build_group_file(
        out_name="tactics_strategy_extended.txt",
        header_title="Extended Chess Tactics and Positional Strategy",
        topics=[
            ("Battery (chess)", "https://en.wikipedia.org/wiki/Battery_(chess)"),
            ("Deflection (chess)", "https://en.wikipedia.org/wiki/Deflection_(chess)"),
            ("Decoy (chess)", "https://en.wikipedia.org/wiki/Decoy_(chess)"),
            ("Overloading (chess)", "https://en.wikipedia.org/wiki/Overloading_(chess)"),
            ("Interference (chess)", "https://en.wikipedia.org/wiki/Interference_(chess)"),
            ("Zwischenzug", "https://en.wikipedia.org/wiki/Zwischenzug"),
            ("Zugzwang", "https://en.wikipedia.org/wiki/Zugzwang"),
            ("Pawn structure", "https://en.wikipedia.org/wiki/Pawn_structure"),
            ("Minority attack", "https://en.wikipedia.org/wiki/Minority_attack"),
            ("Isolated pawn", "https://en.wikipedia.org/wiki/Isolated_pawn"),
            ("Outpost (chess)", "https://en.wikipedia.org/wiki/Outpost_(chess)"),
            ("Fianchetto", "https://en.wikipedia.org/wiki/Fianchetto"),
        ],
    )

    # 6. Extended Endgame Principles
    build_group_file(
        out_name="endgame_extended.txt",
        header_title="Extended Chess Endgame Concepts",
        topics=[
            ("Opposition (chess)", "https://en.wikipedia.org/wiki/Opposition_(chess)"),
            ("Key square", "https://en.wikipedia.org/wiki/Key_square"),
            ("Triangulation (chess)", "https://en.wikipedia.org/wiki/Triangulation_(chess)"),
            ("Passed pawn", "https://en.wikipedia.org/wiki/Passed_pawn"),
            ("Fortress (chess)", "https://en.wikipedia.org/wiki/Fortress_(chess)"),
            ("Opposite-colored bishops endgame", "https://en.wikipedia.org/wiki/Opposite-colored_bishops_endgame"),
        ],
    )

    # Archive to Google Drive
    DRIVE_UAS_DIR.mkdir(parents=True, exist_ok=True)
    for f in sorted(UAS_DATA_DIR.glob("*.txt")):
        shutil.copy2(f, DRIVE_UAS_DIR / f.name)

    print("\n=== FINAL data_uas/ SUMMARY ===")
    total_bytes = 0
    for f in sorted(UAS_DATA_DIR.glob("*.txt")):
        sz = f.stat().st_size
        total_bytes += sz
        print(f"  - {f.name:34s} {sz:>8d} bytes")
    print(f"Total corpus size: {total_bytes / 1024:.1f} KB ({len(list(UAS_DATA_DIR.glob('*.txt')))} files)")


if __name__ == "__main__":
    main()
