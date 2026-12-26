from pathlib import Path

from uas.config import UAS_DATA_DIR

REPO_BLOB_BASE = "https://github.com/ach-reihan/chess-learning-rag/blob/main/data_uas"

FILE_DEFAULT_URLS = {
    name: f"{REPO_BLOB_BASE}/{name}"
    for name in [
        "champions.txt",
        "champions_matches_2023_2026.txt",
        "endgame.txt",
        "endgame_extended.txt",
        "glossary_terms.txt",
        "middlegame.txt",
        "openings_extended.txt",
        "openings_ideas.txt",
        "openings_names.txt",
        "repertoire_general.txt",
        "repertoire_personal.txt",
        "rules_fide.txt",
        "tactics_strategy_extended.txt",
    ]
}

_FILE_LINES_CACHE: dict[str, list[str]] = {}


def _get_file_lines(src_name: str, data_dir: Path = UAS_DATA_DIR) -> list[str]:
    if src_name not in _FILE_LINES_CACHE:
        p = data_dir / src_name
        if p.exists():
            _FILE_LINES_CACHE[src_name] = p.read_text(encoding="utf-8", errors="replace").splitlines()
        else:
            _FILE_LINES_CACHE[src_name] = []
    return _FILE_LINES_CACHE[src_name]


def find_chunk_line(src_name: str, chunk_text: str, data_dir: Path = UAS_DATA_DIR) -> int | None:
    """Locate the 1-based line number of a chunk inside its processed data_uas/*.txt file."""
    if not chunk_text:
        return None
    file_lines = _get_file_lines(src_name, data_dir)
    if not file_lines:
        return None

    # Skip the synthetic [Source: ... | Category: ...] prefix line added during chunking
    candidates = []
    for raw_ln in chunk_text.splitlines():
        s = raw_ln.strip()
        if not s or s.startswith("[Source:"):
            continue
        if len(s) >= 12:
            candidates.append(s)
        if len(candidates) >= 3:
            break

    for cand in candidates:
        probe_short = cand[:45].lower()
        for idx, fln in enumerate(file_lines, 1):
            if probe_short in fln.lower():
                return idx
    return None


def resolve_source_url(source: str, section: str = "", text: str = "") -> str:
    """Return a clickable GitHub URL pointing directly to the processed data_uas file (and line)."""
    src_name = Path(source).name
    base_url = FILE_DEFAULT_URLS.get(src_name, f"{REPO_BLOB_BASE}/{src_name}")
    line_no = find_chunk_line(src_name, text)
    if line_no is not None:
        return f"{base_url}#L{line_no}"
    return base_url
