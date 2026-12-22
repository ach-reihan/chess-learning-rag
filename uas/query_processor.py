import re
from dataclasses import dataclass


SYNONYM_EXPANSIONS = [
    (r"\bthreefold\b", "threefold repetition same position three times Article 9.2"),
    (r"\bfivefold\b", "fivefold repetition same position five times Article 9.6.1"),
    (r"\b50[- ]move\b|\bfifty[- ]move\b", "50-move rule 50 consecutive moves without pawn move or capture Article 9.3"),
    (r"\b75[- ]move\b|\bseventy[- ]five[- ]move\b", "75-move rule 75 consecutive moves without pawn move or capture Article 9.6.2"),
    (r"\btouch[- ]move\b", "touch-move deliberately touches move or capture Article 4.3"),
    (r"\ben passant\b", "en passant capture two squares Article 3.7.3"),
    (r"\bcastling\b", "castling king rook Article 3.8.2"),
    (r"\bstalemate\b", "stalemate draw Article 5.2.1"),
]

# Detect algebraic move like "1.e4" or "3.Nc3" and produce spaced variant "1. e4", "3. Nc3"
COMPACT_MOVE_RE = re.compile(r"\b(\d+\.{1,3})([KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|O-O-O|O-O)")


@dataclass
class ProcessedQuery:
    original: str
    rewritten: str
    bm25_tokens: list[str]
    intent_categories: list[str]
    is_rules_query: bool
    is_personal_query: bool


def chess_tokenize(text: str) -> list[str]:
    """Chess-aware tokenizer preserving algebraic moves while ignoring annotation marks (!, ?, etc.)."""
    cleaned = text.lower()
    cleaned = re.sub(r"[!?*]+", "", cleaned)
    # Normalize "1. e4" and "1.e4" -> "1.e4" AND keep standalone square/piece token "e4"
    spaced_moves = re.findall(r"\b\d+\.{1,3}\s+[a-z0-9\-+=#]+\b", cleaned)
    extra = [re.sub(r"\s+", "", m) for m in spaced_moves]
    tokens = re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)?|o-o-o|o-o", cleaned)
    return tokens + extra


def detect_intent(q_lower: str) -> tuple[list[str], bool, bool]:
    categories: list[str] = []
    is_personal = any(
        kw in q_lower
        for kw in ["in my ", "my reply", "do i play", "how do i answer", "my scandinavian", "2.d5 after 1.d4 c6"]
    )
    is_rules = any(
        kw in q_lower
        for kw in [
            "rule", "castling", "touch-move", "stalemate", "en passant",
            "50-move", "fifty-move", "75-move", "seventy-five",
            "repetition", "threefold", "fivefold", "j'adoube", "illegal",
        ]
    )

    if is_personal:
        categories.append("personal_repertoire")
    if "general repertoire" in q_lower:
        categories.append("general_repertoire")
    if is_rules:
        categories.extend(["rules", "glossary"])
    if any(kw in q_lower for kw in ["champion", "world chess championship", "gukesh", "sindarov", "steinitz", "ding liren", "nepomniachtchi", "2023", "2024", "2026"]):
        categories.append("champions")
    if any(kw in q_lower for kw in ["lucena", "philidor", "endgame", "opposition", "key square", "triangulation", "fortress", "passed pawn"]):
        categories.append("endgame")
    if any(kw in q_lower for kw in ["fork", "pin", "skewer", "discovered attack", "deflection", "decoy", "overload", "interference", "zwischenzug", "zugzwang", "battery", "minority attack", "outpost", "isolated pawn", "middlegame"]):
        categories.append("middlegame")
    if any(kw in q_lower for kw in ["opening moves", "queen's gambit", "scandinavian", "caro-kann", "slav", "king's indian", "nimzo-indian", "english opening", "dutch defense", "eco"]):
        categories.append("openings")

    return list(dict.fromkeys(categories)), is_rules, is_personal


def process_query(query: str) -> ProcessedQuery:
    q_lower = query.lower()
    expansions: list[str] = []

    for pattern, hint in SYNONYM_EXPANSIONS:
        if re.search(pattern, q_lower):
            expansions.append(hint)

    # Add spaced algebraic move forms (e.g., 1.e4 d5 2.Nf3 -> 1. e4 d5 2. Nf3)
    spaced = COMPACT_MOVE_RE.sub(r"\1 \2", query)
    if spaced != query:
        expansions.append(spaced)

    intent_cats, is_rules, is_personal = detect_intent(q_lower)
    if is_personal:
        expansions.append("Personal Repertoire")

    rewritten = query if not expansions else f"{query} ({' ; '.join(expansions)})"
    bm25_tokens = chess_tokenize(rewritten)

    return ProcessedQuery(
        original=query,
        rewritten=rewritten,
        bm25_tokens=bm25_tokens,
        intent_categories=intent_cats,
        is_rules_query=is_rules,
        is_personal_query=is_personal,
    )
