from pathlib import Path

REPO_BLOB_BASE = "https://github.com/ach-reihan/chess-learning-rag/blob/main/data_uas"

WIKI_KEYWORDS = [
    ("world chess championship 2026", "https://en.wikipedia.org/wiki/World_Chess_Championship_2026"),
    ("world chess championship 2024", "https://en.wikipedia.org/wiki/World_Chess_Championship_2024"),
    ("world chess championship 2023", "https://en.wikipedia.org/wiki/World_Chess_Championship_2023"),
    ("caro-kann", "https://en.wikipedia.org/wiki/Caro-Kann_Defense"),
    ("slav defense", "https://en.wikipedia.org/wiki/Slav_Defense"),
    ("king's indian", "https://en.wikipedia.org/wiki/King%27s_Indian_Defense"),
    ("nimzo-indian", "https://en.wikipedia.org/wiki/Nimzo-Indian_Defense"),
    ("english opening", "https://en.wikipedia.org/wiki/English_Opening"),
    ("dutch defense", "https://en.wikipedia.org/wiki/Dutch_Defense"),
    ("scandinavian", "https://en.wikipedia.org/wiki/Scandinavian_Defense"),
    ("queen's gambit", "https://en.wikipedia.org/wiki/Queen%27s_Gambit"),
    ("lucena", "https://en.wikipedia.org/wiki/Lucena_position"),
    ("philidor", "https://en.wikipedia.org/wiki/Philidor_position"),
    ("opposition", "https://en.wikipedia.org/wiki/Opposition_(chess)"),
    ("key square", "https://en.wikipedia.org/wiki/Key_square"),
    ("triangulation", "https://en.wikipedia.org/wiki/Triangulation_(chess)"),
    ("passed pawn", "https://en.wikipedia.org/wiki/Passed_pawn"),
    ("fortress", "https://en.wikipedia.org/wiki/Fortress_(chess)"),
    ("opposite-colored", "https://en.wikipedia.org/wiki/Opposite-colored_bishops_endgame"),
    ("battery", "https://en.wikipedia.org/wiki/Battery_(chess)"),
    ("deflection", "https://en.wikipedia.org/wiki/Deflection_(chess)"),
    ("decoy", "https://en.wikipedia.org/wiki/Decoy_(chess)"),
    ("overloading", "https://en.wikipedia.org/wiki/Overloading_(chess)"),
    ("interference", "https://en.wikipedia.org/wiki/Interference_(chess)"),
    ("zwischenzug", "https://en.wikipedia.org/wiki/Zwischenzug"),
    ("zugzwang", "https://en.wikipedia.org/wiki/Zugzwang"),
    ("pawn structure", "https://en.wikipedia.org/wiki/Pawn_structure"),
    ("minority attack", "https://en.wikipedia.org/wiki/Minority_attack"),
    ("isolated pawn", "https://en.wikipedia.org/wiki/Isolated_pawn"),
    ("outpost", "https://en.wikipedia.org/wiki/Outpost_(chess)"),
    ("fianchetto", "https://en.wikipedia.org/wiki/Fianchetto"),
    ("fork (chess)", "https://en.wikipedia.org/wiki/Fork_(chess)"),
    ("pin (chess)", "https://en.wikipedia.org/wiki/Pin_(chess)"),
    ("skewer (chess)", "https://en.wikipedia.org/wiki/Skewer_(chess)"),
    ("discovered attack", "https://en.wikipedia.org/wiki/Discovered_attack"),
    ("chess tactic", "https://en.wikipedia.org/wiki/Chess_tactic"),
]

FILE_DEFAULT_URLS = {
    "rules_fide.txt": "https://handbook.fide.com/chapter/E012023",
    "repertoire_personal.txt": f"{REPO_BLOB_BASE}/repertoire_personal.txt",
    "repertoire_general.txt": f"{REPO_BLOB_BASE}/repertoire_general.txt",
    "openings_names.txt": "https://github.com/lichess-org/chess-openings",
    "openings_ideas.txt": "https://en.wikipedia.org/wiki/Queen%27s_Gambit",
    "openings_extended.txt": "https://en.wikipedia.org/wiki/Caro-Kann_Defense",
    "middlegame.txt": "https://www.gutenberg.org/ebooks/5614",
    "tactics_strategy_extended.txt": "https://en.wikipedia.org/wiki/Chess_tactic",
    "endgame.txt": "https://www.gutenberg.org/ebooks/33870",
    "endgame_extended.txt": "https://en.wikipedia.org/wiki/Opposition_(chess)",
    "champions.txt": "https://en.wikipedia.org/wiki/World_Chess_Championship",
    "champions_matches_2023_2026.txt": "https://en.wikipedia.org/wiki/World_Chess_Championship_2026",
    "glossary_terms.txt": "https://en.wikipedia.org/wiki/Glossary_of_chess",
}


def resolve_source_url(source: str, section: str = "", text: str = "") -> str:
    """Return a real clickable URL for a given retrieved chunk."""
    src_name = Path(source).name
    probe = f"{section}\n{text[:400]}".lower()

    if src_name == "glossary_terms.txt" and "fide laws" in probe:
        return "https://handbook.fide.com/chapter/E012023"

    if src_name in {
        "openings_ideas.txt",
        "openings_extended.txt",
        "middlegame.txt",
        "tactics_strategy_extended.txt",
        "endgame.txt",
        "endgame_extended.txt",
        "champions_matches_2023_2026.txt",
    }:
        for kw, url in WIKI_KEYWORDS:
            if kw in probe:
                return url

    return FILE_DEFAULT_URLS.get(src_name, f"{REPO_BLOB_BASE}/{src_name}")
