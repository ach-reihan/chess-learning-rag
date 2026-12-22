import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

FILE_METADATA_MAP = {
    "rules_fide.txt": ("rules", "official_fide_2023"),
    "repertoire_personal.txt": ("personal_repertoire", "personal_pgn"),
    "repertoire_general.txt": ("general_repertoire", "general_pgn_study"),
    "openings_names.txt": ("openings", "eco_index"),
    "openings_ideas.txt": ("openings", "reference_wiki"),
    "openings_extended.txt": ("openings", "reference_wiki"),
    "middlegame.txt": ("middlegame", "classic_and_wiki"),
    "tactics_strategy_extended.txt": ("middlegame", "reference_wiki"),
    "endgame.txt": ("endgame", "historical_book_and_wiki"),
    "endgame_extended.txt": ("endgame", "reference_wiki"),
    "champions.txt": ("champions", "reference_wiki"),
    "champions_matches_2023_2026.txt": ("champions", "reference_wiki"),
    "glossary_terms.txt": ("glossary", "synonym_bridge_and_wiki"),
}


def _make_doc(text: str, source: str, section: str, category: str, authority: str) -> Document:
    prefix = f"[Source: {source} | Category: {category} | Authority: {authority} | Section: {section}]\n"
    return Document(
        page_content=prefix + text.strip(),
        metadata={
            "source": source,
            "category": category,
            "authority": authority,
            "section": section,
        },
    )


def _chunk_repertoire(text: str, source: str, category: str, authority: str) -> list[Document]:
    # Each variation block separated by "---" stays intact with its Header + Label + Moves
    raw_blocks = re.split(r"\n\s*---\s*\n", text)
    docs: list[Document] = []
    sub_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)

    for blk in raw_blocks:
        blk = blk.strip()
        if not blk or blk.startswith("# Personal Chess") or blk.startswith("# General Chess"):
            lines = [ln for ln in blk.splitlines() if not ln.startswith("# ")]
            blk = "\n".join(lines).strip()
            if not blk:
                continue

        first_line = blk.splitlines()[0].lstrip("#").strip()[:90]
        if len(blk) <= 1500:
            docs.append(_make_doc(blk, source, first_line, category, authority))
        else:
            # Preserve header lines (Source, Orientation, Label) if a very long block must be split
            header_lines = []
            for ln in blk.splitlines():
                if ln.startswith(("### ", "Source PGN:", "Repertoire Color", "Label:", "Opponent / Line:")):
                    header_lines.append(ln)
            header_ctx = "\n".join(header_lines)
            for idx, part in enumerate(sub_splitter.split_text(blk), 1):
                body = part if idx == 1 else f"{header_ctx}\n{part}"
                docs.append(_make_doc(body, source, f"{first_line} (part {idx})", category, authority))
    return docs


def _chunk_fide_rules(text: str, source: str, category: str, authority: str) -> list[Document]:
    # Group by FIDE top-level / two-level clause (e.g. "Article 3", "3.7", "9.6") so sub-clauses stay together
    lines = text.splitlines()
    docs: list[Document] = []
    current_section = "FIDE Laws of Chess 2023"
    buf: list[str] = []

    clause_re = re.compile(r"^(Article\s+\d+:.*|\d+\.\d+\.?\s+.*|Appendix\s+[A-Z]\..*)$")

    def flush():
        joined = "\n".join(buf).strip()
        if len(joined) < 40:
            return
        if len(joined) <= 1100:
            docs.append(_make_doc(joined, source, current_section, category, authority))
        else:
            splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=180)
            for idx, part in enumerate(splitter.split_text(joined), 1):
                docs.append(_make_doc(part, source, f"{current_section} (part {idx})", category, authority))

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if clause_re.match(s) and len("\n".join(buf)) >= 120:
            flush()
            buf = [s]
            current_section = s[:80]
        else:
            buf.append(s)
            if clause_re.match(s) and current_section == "FIDE Laws of Chess 2023":
                current_section = s[:80]
    flush()
    return docs


def _chunk_eco_index(text: str, source: str, category: str, authority: str, group_size: int = 12) -> list[Document]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("ECO:")]
    docs: list[Document] = []
    for i in range(0, len(lines), group_size):
        batch = lines[i : i + group_size]
        first_eco = batch[0].split("|")[0].replace("ECO:", "").strip()
        last_eco = batch[-1].split("|")[0].replace("ECO:", "").strip()
        sec = f"ECO {first_eco}-{last_eco}"
        docs.append(_make_doc("\n".join(batch), source, sec, category, authority))
    return docs


def _chunk_structured_prose(text: str, source: str, category: str, authority: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=650,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    heading_re = re.compile(r"^(#{2,3}\s+.*|={2,}\s+[^=]+\s+={2,})$")
    docs: list[Document] = []
    current_section = source.replace(".txt", "")
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if len(body) < 30:
            return
        # Mark classical book sections explicitly so reranker/LLM know era
        sec_auth = authority
        if source == "endgame.txt" and "PART 2:" in current_section.upper():
            sec_auth = "historical_book_1921"
        elif source == "endgame.txt" and ("LUCENA" in current_section.upper() or "PHILIDOR" in current_section.upper()):
            sec_auth = "reference_wiki"
        elif source == "middlegame.txt" and "PART 2:" in current_section.upper():
            sec_auth = "historical_book_1915"
        elif source == "middlegame.txt":
            sec_auth = "reference_wiki"

        for part in splitter.split_text(body):
            docs.append(_make_doc(part, source, current_section, category, sec_auth))

    for ln in text.splitlines():
        s = ln.strip()
        if heading_re.match(s):
            flush()
            current_section = s.strip("#= ").strip()[:90]
            buf = [s]
        else:
            if s != "---":
                buf.append(ln)
    flush()
    return docs


def load_and_chunk_uas(data_dir: str | Path) -> list[Document]:
    target = Path(data_dir)
    all_docs: list[Document] = []

    for fp in sorted(target.glob("*.txt")):
        name = fp.name
        text = fp.read_text(encoding="utf-8", errors="replace")
        category, authority = FILE_METADATA_MAP.get(name, ("general", "reference"))

        if name in {"repertoire_personal.txt", "repertoire_general.txt"}:
            all_docs.extend(_chunk_repertoire(text, name, category, authority))
        elif name == "rules_fide.txt":
            all_docs.extend(_chunk_fide_rules(text, name, category, authority))
        elif name == "openings_names.txt":
            all_docs.extend(_chunk_eco_index(text, name, category, authority, group_size=12))
        else:
            all_docs.extend(_chunk_structured_prose(text, name, category, authority))

    return all_docs
