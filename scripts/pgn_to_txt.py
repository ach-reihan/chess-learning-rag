import re
from pathlib import Path
import chess
import chess.pgn


NAG_SYMBOLS = {
    1: "!",
    2: "?",
    3: "!!",
    4: "??",
    5: "!?",
    6: "?!",
}

EVAL_RE = re.compile(r"\[%eval\s+([^\]]+)\]")
TAG_RE = re.compile(r"\[%[a-zA-Z0-9_]+[^\]]*\]")


def get_node_comment(node: chess.pgn.GameNode) -> str:
    parts: list[str] = []

    if hasattr(node, "starting_comments") and node.starting_comments:
        parts.extend(str(c) for c in node.starting_comments if c)
    elif hasattr(node, "starting_comment") and node.starting_comment:
        parts.append(str(node.starting_comment))

    if hasattr(node, "comments") and node.comments:
        parts.extend(str(c) for c in node.comments if c)
    elif hasattr(node, "comment") and node.comment:
        parts.append(str(node.comment))

    return " ".join(parts).strip()


def interpret_eval(eval_str: str) -> str:
    if not eval_str:
        return "Not specified"
    s = eval_str.strip()
    if s.startswith("#-"):
        return f"{s} (Black has forced mate)"
    if s.startswith("#"):
        return f"{s} (White has forced mate)"
    try:
        val = float(s)
    except ValueError:
        return s

    if val >= 0.50:
        desc = "White is better"
    elif val >= 0.20:
        desc = "White is slightly better"
    elif val <= -0.50:
        desc = "Black is better"
    elif val <= -0.20:
        desc = "Black is slightly better"
    else:
        desc = "Equal"
    return f"{s} ({desc})"


def clean_comment(raw_comment: str) -> tuple[str, str]:
    """Extract [%eval ...] if present and remove [%cal], [%csl], [%eval], etc."""
    if not raw_comment:
        return "", ""

    eval_match = EVAL_RE.findall(raw_comment)
    eval_str = eval_match[-1].strip() if eval_match else ""

    text = TAG_RE.sub("", raw_comment)
    text = text.replace(r"\.", ".").replace("**", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line).strip()
    return cleaned, eval_str


def derive_opening_name(game: chess.pgn.Game, pgn_path: Path) -> str:
    opening = game.headers.get("Opening", "").strip()
    if opening and opening != "?":
        chapter = game.headers.get("ChapterName", "").strip()
        if chapter and chapter != "?" and chapter.lower() not in opening.lower():
            return f"{opening} ({chapter})"
        return opening

    study = game.headers.get("StudyName", "").strip()
    chapter = game.headers.get("ChapterName", "").strip()
    if study and study != "?" and chapter and chapter != "?":
        return f"{study}: {chapter}"

    event = game.headers.get("Event", "").strip()
    if event and event != "?":
        return event

    return pgn_path.stem.replace("_", " ").replace("-", " ")


def collect_leaf_paths(node: chess.pgn.GameNode):
    if not node.variations:
        yield []
        return
    for child in node.variations:
        for tail in collect_leaf_paths(child):
            yield [child] + tail


def format_path_block(
    game: chess.pgn.Game,
    path_nodes: list[chess.pgn.ChildNode],
    pgn_path: Path,
    repertoire_type: str,
    block_index: int,
) -> str:
    board = game.board()
    opening = derive_opening_name(game, pgn_path)
    orientation_raw = game.headers.get("Orientation", "").strip().lower()
    orientation = orientation_raw.capitalize() if orientation_raw in {"white", "black"} else "Unknown"

    move_tokens: list[str] = []
    plain_san_seq: list[str] = []
    comments: list[str] = []

    root_comment, root_eval = clean_comment(get_node_comment(game))
    last_eval = root_eval
    if root_comment:
        comments.append(f"[Setup]: {root_comment}")

    for node in path_nodes:
        move = node.move
        move_num = board.fullmove_number
        is_white = board.turn == chess.WHITE
        san = board.san(move)
        plain_san_seq.append(san)

        nags = "".join(NAG_SYMBOLS[n] for n in sorted(node.nags) if n in NAG_SYMBOLS)
        annotated_san = f"{san}{nags}"

        if is_white:
            move_tokens.append(f"{move_num}. {annotated_san}")
            move_ref = f"{move_num}. {annotated_san}"
        else:
            if not move_tokens:
                move_tokens.append(f"{move_num}... {annotated_san}")
            else:
                move_tokens.append(annotated_san)
            move_ref = f"{move_num}... {annotated_san}"

        cleaned_cmt, node_eval = clean_comment(get_node_comment(node))
        if node_eval:
            last_eval = node_eval
        if cleaned_cmt:
            comments.append(f"[After {move_ref}]: {cleaned_cmt}")

        board.push(move)

    moves_text = " ".join(move_tokens)
    eval_text = interpret_eval(last_eval) if last_eval else "Not specified"

    labels = [repertoire_type]
    if plain_san_seq[:3] == ["d4", "c6", "d5"]:
        labels.append(
            "1.d4 c6 2.d5 = surprise line for a specific opponent; Black is better"
        )

    comment_block = " | ".join(comments) if comments else "None"

    lines = [
        f"### Variation {block_index}: {opening}",
        f"Source PGN: {pgn_path.name}",
        f"Repertoire Color (Orientation): {orientation}",
        f"Label: {'; '.join(labels)}",
        f"Moves: {moves_text}",
        f"Final Evaluation: {eval_text}",
        f"Comments: {comment_block}",
    ]
    return "\n".join(lines)


def convert_pgn_folder(
    input_dir: Path,
    output_file: Path,
    repertoire_type: str,
    header_title: str,
) -> list[str]:
    pgn_files = sorted(input_dir.rglob("*.pgn"))
    blocks: list[str] = []
    block_counter = 1

    for pgn_path in pgn_files:
        with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                for path_nodes in collect_leaf_paths(game):
                    if not path_nodes:
                        continue
                    block = format_path_block(
                        game=game,
                        path_nodes=path_nodes,
                        pgn_path=pgn_path,
                        repertoire_type=repertoire_type,
                        block_index=block_counter,
                    )
                    blocks.append(block)
                    block_counter += 1

    output_file.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# {header_title}\n"
        f"# Generated from PGN files in: {input_dir.name}\n"
        f"# Total variation blocks: {len(blocks)}\n\n"
    )
    output_file.write_text(header + "\n\n---\n\n".join(blocks) + "\n", encoding="utf-8")
    return blocks


def main():
    drive_root = Path("/content/drive/MyDrive/Chess Learning Assistant RAG")
    data_dir = Path("/content/chess-learning-rag/data")

    personal_blocks = convert_pgn_folder(
        input_dir=drive_root / "Personal Repertoire",
        output_file=data_dir / "repertoire_personal.txt",
        repertoire_type="Personal Repertoire",
        header_title="Personal Chess Opening Repertoire",
    )

    general_blocks = convert_pgn_folder(
        input_dir=drive_root / "General Repertoire",
        output_file=data_dir / "repertoire_general.txt",
        repertoire_type="General Repertoire",
        header_title="General Chess Opening Repertoire (PGN Studies)",
    )

    print(f"Personal Repertoire -> {len(personal_blocks)} variation blocks saved to data/repertoire_personal.txt")
    print(f"General Repertoire  -> {len(general_blocks)} variation blocks saved to data/repertoire_general.txt")

    print("\n=== 3 SAMPLE BLOCKS FROM repertoire_personal.txt ===")
    seen_sources = set()
    samples = []
    for blk in personal_blocks:
        src_line = [ln for ln in blk.splitlines() if ln.startswith("Source PGN:")][0]
        if src_line not in seen_sources:
            seen_sources.add(src_line)
            samples.append(blk)
        if len(samples) == 3:
            break

    for i, blk in enumerate(samples, 1):
        print(f"\n[Sample {i}]\n{blk}")

    personal_text = (data_dir / "repertoire_personal.txt").read_text(encoding="utf-8")
    general_text = (data_dir / "repertoire_general.txt").read_text(encoding="utf-8")
    leaked = [
        tag for tag in ["[%cal", "[%eval", "[%csl"]
        if tag in personal_text or tag in general_text
    ]
    print(f"\nLeaked PGN tags check: {leaked if leaked else 'CLEAN (0 leaked tags)'}")


if __name__ == "__main__":
    main()
