import csv
import io
import re
import shutil
from pathlib import Path

import chess
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "ChessLearningAssistantRAG/1.0 (Academic Course Project)"
}

ACCESS_DATE = "2026-12-16"
DATA_DIR = Path("/content/chess-learning-rag/data")
DRIVE_ROOT = Path("/content/drive/MyDrive/Chess Learning Assistant RAG")


def fetch_text(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.text


def build_rules_fide():
    url = "https://handbook.fide.com/chapter/E012023"
    html = fetch_text(url)
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    raw_text = soup.get_text("\n")
    lines = [ln.strip() for ln in raw_text.splitlines()]
    lines = [ln for ln in lines if ln and ln != "Description: A description..."]

    # Slice from "FIDE LAWS OF CHESS" up to before "Appendix D." (keep Basic + Competitive + Appendices A-C)
    start_idx = 0
    end_idx = len(lines)
    for i, ln in enumerate(lines):
        if ln == "FIDE LAWS OF CHESS":
            start_idx = i
            break
    for i in range(start_idx, len(lines)):
        if ln := lines[i]:
            if ln.startswith("Appendix D."):
                end_idx = i
                break

    body = "\n".join(lines[start_idx:end_idx])
    header = (
        "# FIDE Laws of Chess (2023)\n"
        f"# Source: {url}\n"
        f"# Accessed: {ACCESS_DATE}\n\n"
    )
    out_path = DATA_DIR / "rules_fide.txt"
    out_path.write_text(header + body + "\n", encoding="utf-8")
    print(f"[OK] rules_fide.txt -> {out_path.stat().st_size} bytes")


def build_openings_names():
    base_url = "https://raw.githubusercontent.com/lichess-org/chess-openings/master"
    files = ["a.tsv", "b.tsv", "c.tsv", "d.tsv", "e.tsv"]

    # Keep only openings relevant to our repertoire and curriculum
    include_keywords = [
        "Queen's Gambit",
        "Slav Defense",
        "Caro-Kann",
        "Scandinavian",
        "Tennison",
        "English Opening",
        "King's Indian",
        "Nimzo-Indian",
        "Queen's Indian",
        "Dutch Defense",
        "London System",
    ]

    entries = []
    for fname in files:
        tsv_text = fetch_text(f"{base_url}/{fname}")
        reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
        for row in reader:
            name = (row.get("name") or "").strip()
            eco = (row.get("eco") or "").strip()
            pgn = (row.get("pgn") or "").strip()
            if any(kw.lower() in name.lower() for kw in include_keywords):
                entries.append(f"ECO: {eco} | Opening: {name} | Moves: {pgn}")

    header = (
        "# Chess Opening Names and ECO Codes\n"
        "# Source: https://github.com/lichess-org/chess-openings (a.tsv - e.tsv)\n"
        f"# Accessed: {ACCESS_DATE}\n"
        f"# Filtered relevant entries: {len(entries)}\n\n"
    )
    out_path = DATA_DIR / "openings_names.txt"
    out_path.write_text(header + "\n".join(entries) + "\n", encoding="utf-8")
    print(f"[OK] openings_names.txt -> {len(entries)} entries ({out_path.stat().st_size} bytes)")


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

    # Remove trailing boilerplate sections
    cut_markers = ["== See also ==", "== Notes ==", "== References ==", "== External links ==", "== Further reading =="]
    for marker in cut_markers:
        if marker in text:
            text = text.split(marker, 1)[0]
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build_openings_ideas():
    qg_url = "https://en.wikipedia.org/wiki/Queen%27s_Gambit"
    scandi_url = "https://en.wikipedia.org/wiki/Scandinavian_Defense"

    qg_text = fetch_wikipedia_extract("Queen's Gambit")
    scandi_text = fetch_wikipedia_extract("Scandinavian Defense")

    content = (
        "# Chess Opening Ideas: Queen's Gambit & Scandinavian Defense\n"
        f"# Sources: {qg_url} | {scandi_url}\n"
        f"# Accessed: {ACCESS_DATE}\n\n"
        "========================================\n"
        "PART 1: QUEEN'S GAMBIT\n"
        f"Source: {qg_url}\n"
        "========================================\n\n"
        f"{qg_text}\n\n"
        "========================================\n"
        "PART 2: SCANDINAVIAN DEFENSE\n"
        f"Source: {scandi_url}\n"
        "========================================\n\n"
        f"{scandi_text}\n"
    )
    out_path = DATA_DIR / "openings_ideas.txt"
    out_path.write_text(content, encoding="utf-8")
    print(f"[OK] openings_ideas.txt -> {out_path.stat().st_size} bytes")


def build_champions():
    url = "https://en.wikipedia.org/wiki/World_Chess_Championship"
    prose = fetch_wikipedia_extract("World Chess Championship")

    # Also parse wikitables from HTML so the full list of champions & matches is preserved cleanly
    html = fetch_text(url)
    soup = BeautifulSoup(html, "lxml")

    table_blocks = []
    for idx, table in enumerate(soup.select("table.wikitable"), 1):
        rows = []
        for tr in table.select("tr"):
            cells = [re.sub(r"\[\d+\]", "", c.get_text(" ", strip=True)) for c in tr.select("th, td")]
            cells = [re.sub(r"\s+", " ", c).strip() for c in cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows and any("Steinitz" in r or "Sindarov" in r or "Gukesh" in r for r in rows):
            table_blocks.append(f"--- Championship Table {idx} ---\n" + "\n".join(rows))

    content = (
        "# World Chess Champions (through December 2026)\n"
        f"# Source: {url}\n"
        f"# Accessed: {ACCESS_DATE}\n\n"
        "## Overview and History\n\n"
        f"{prose}\n\n"
        "## Championship Tables (Parsed from Wikipedia)\n\n"
        + "\n\n".join(table_blocks)
        + "\n"
    )
    out_path = DATA_DIR / "champions.txt"
    out_path.write_text(content, encoding="utf-8")
    print(f"[OK] champions.txt -> {out_path.stat().st_size} bytes (tables included: {len(table_blocks)})")


def verify_moves_legal(san_moves: list[str]) -> bool:
    board = chess.Board()
    for san in san_moves:
        board.push_san(san)
    return True


def enrich_general_repertoire():
    out_path = DATA_DIR / "repertoire_general.txt"
    existing = out_path.read_text(encoding="utf-8")
    marker = "## General Repertoire Reference Summary"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip() + "\n"

    reference_lines = [
        ("White", "1...d5 2.c4 e6 (QGD)", "Queen's Gambit Declined, Exchange (D35)", ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "cxd5", "exd5", "Bg5", "Be7", "e3"], "1.d4 d5 2.c4 e6 3.Nc3 Nf6 4.cxd5 exd5 5.Bg5 Be7 6.e3", "Minority attack with b4-b5 on the queenside."),
        ("White", "1...d5 2.c4 dxc4 (QGA)", "Queen's Gambit Accepted", ["d4", "d5", "c4", "dxc4", "e3", "Nf6", "Bxc4", "e6", "Nf3", "c5", "O-O"], "1.d4 d5 2.c4 dxc4 3.e3 Nf6 4.Bxc4 e6 5.Nf3 c5 6.O-O", "Play 3.e3 to recover the c4 pawn cleanly, develop pieces rapidly, and control the center."),
        ("White", "1...d5 2.c4 c6 (Slav)", "Slav Exchange (D14)", ["d4", "d5", "c4", "c6", "Nf3", "Nf6", "cxd5", "cxd5", "Nc3", "Nc6", "Bf4"], "1.d4 d5 2.c4 c6 3.Nf3 Nf6 4.cxd5 cxd5 5.Nc3 Nc6 6.Bf4", "Symmetrical pawn structure; contest the open c-file and keep active piece play."),
        ("White", "1...Nf6 2.c4 g6", "King's Indian, Classical", ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6", "Nf3", "O-O", "Be2", "e5", "O-O"], "1.d4 Nf6 2.c4 g6 3.Nc3 Bg7 4.e4 d6 5.Nf3 O-O 6.Be2 e5 7.O-O", "Claim central space and expand on the queenside."),
        ("White", "1...Nf6 2.c4 e6 3.Nc3 Bb4", "Nimzo-Indian, Rubinstein 4.e3", ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "e3"], "1.d4 Nf6 2.c4 e6 3.Nc3 Bb4 4.e3", "Solid development supporting the center and preparing Bd3/Nf3."),
        ("White", "1...Nf6 2.c4 e6 3.Nf3 b6", "Queen's Indian, 4.g3", ["d4", "Nf6", "c4", "e6", "Nf3", "b6", "g3"], "1.d4 Nf6 2.c4 e6 3.Nf3 b6 4.g3", "Fianchetto the light-squared bishop on g2 to oppose Black's bishop on b7."),
        ("White", "1...f5", "Dutch Defense, 2.g3", ["d4", "f5", "g3", "Nf6", "Bg2"], "1.d4 f5 2.g3 Nf6 3.Bg2", "Fianchetto on g2 to exert pressure along the long light-squared diagonal."),
        ("Black", "1.e4 d5 2.exd5 Nf6 3.Bb5+", "Scandinavian Defense, 3.Bb5+", ["e4", "d5", "exd5", "Nf6", "Bb5+", "Bd7"], "1.e4 d5 2.exd5 Nf6 3.Bb5+ Bd7", "Challenge the checking bishop and regain the d5 pawn cleanly."),
        ("Black", "1.e4 d5 2.Nc3", "Scandinavian Sideline, 2.Nc3", ["e4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Nxf6+", "exf6"], "1.e4 d5 2.Nc3 dxe4 3.Nxe4 Nf6 4.Nxf6+ exf6", "Free piece development after recapturing toward the center."),
        ("Black", "1.d4 (main)", "Slav Defense (D17)", ["d4", "d5", "c4", "c6", "Nf3", "Nf6", "Nc3", "dxc4", "a4", "Bf5"], "1.d4 d5 2.c4 c6 3.Nf3 Nf6 4.Nc3 dxc4 5.a4 Bf5", "Solid defense; bring the light-squared c8 bishop actively to f5 before playing e6."),
        ("Black", "1.d4 d5 2.Bf4", "Against London System", ["d4", "d5", "Bf4", "c5", "e3", "Nc6"], "1.d4 d5 2.Bf4 c5 3.e3 Nc6", "Strike the d4 pawn early with c5 and pressure the center."),
        ("Black", "1.c4", "English Opening, Reversed Sicilian", ["c4", "e5", "Nc3", "Nf6"], "1.c4 e5 2.Nc3 Nf6", "Claim central space with e5 and develop naturally."),
    ]

    blocks = [
        f"\n---\n\n{marker}\n"
        "# Curated general repertoire lines (moves verified legal with python-chess).\n"
    ]
    for idx, (color, vs_line, opening, san_list, moves_str, idea) in enumerate(reference_lines, 1):
        verify_moves_legal(san_list)
        blocks.append(
            f"### General Reference {idx}: {opening}\n"
            f"Repertoire Color: {color}\n"
            f"Opponent / Line: {vs_line}\n"
            f"Label: General Repertoire\n"
            f"Moves: {moves_str}\n"
            f"Main Idea: {idea}"
        )

    out_path.write_text(existing.rstrip() + "\n\n" + "\n\n---\n\n".join(blocks) + "\n", encoding="utf-8")
    print(f"[OK] repertoire_general.txt updated -> {out_path.stat().st_size} bytes")


def inspect_gutenberg_toc():
    books = [
        ("5614 (Lasker - Chess Strategy)", "https://www.gutenberg.org/cache/epub/5614/pg5614-images.html", "/tmp/pg5614.html"),
        ("33870 (Capablanca - Chess Fundamentals)", "https://www.gutenberg.org/cache/epub/33870/pg33870-images.html", "/tmp/pg33870.html"),
    ]
    for label, url, local_path in books:
        html = fetch_text(url)
        Path(local_path).write_text(html, encoding="utf-8")
        soup = BeautifulSoup(html, "lxml")
        print(f"\n=== HEADINGS IN {label} ===")
        for h in soup.select("h1, h2, h3, h4"):
            txt = re.sub(r"\s+", " ", h.get_text(" ", strip=True))
            if txt:
                print(f"  <{h.name}> {txt}")
        plain = soup.get_text(" ", strip=True)
        fork_hits = len(re.findall(r"\bfork\b", plain, flags=re.IGNORECASE))
        print(f"  -> Occurrences of word 'fork': {fork_hits}")


def sync_to_drive():
    # Archive generated knowledge files to Google Drive folders
    mapping = {
        "repertoire_personal.txt": DRIVE_ROOT / "Personal Repertoire" / "repertoire_personal.txt",
        "repertoire_general.txt": DRIVE_ROOT / "General Repertoire" / "repertoire_general.txt",
        "rules_fide.txt": DRIVE_ROOT / "Guide" / "rules_fide.txt",
        "openings_names.txt": DRIVE_ROOT / "Guide" / "openings_names.txt",
        "openings_ideas.txt": DRIVE_ROOT / "Guide" / "openings_ideas.txt",
        "champions.txt": DRIVE_ROOT / "History" / "champions.txt",
    }
    for src_name, dst in mapping.items():
        src = DATA_DIR / src_name
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print("[OK] Synced generated files to Google Drive archive folders.")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    build_rules_fide()
    build_openings_names()
    build_openings_ideas()
    build_champions()
    enrich_general_repertoire()
    sync_to_drive()
    inspect_gutenberg_toc()


if __name__ == "__main__":
    main()
