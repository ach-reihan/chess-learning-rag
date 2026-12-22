import csv
from pathlib import Path

rows = [
    # Core 20 (identical to Tugas for fair head-to-head comparison)
    ("Q01", "core_20", "Rules", "When is castling not allowed?", "If the king or that rook has already moved, if pieces stand between them, or if the king is in check, crosses an attacked square, or lands on one.", "rules_fide.txt"),
    ("Q02", "core_20", "Rules", "What is the touch-move rule?", "A player on the move who deliberately touches a piece must move or capture it if a legal move with it exists.", "rules_fide.txt"),
    ("Q03", "core_20", "Rules", "What is the result of a stalemate?", "The game is drawn.", "rules_fide.txt"),
    ("Q04", "core_20", "Rules", "When can en passant be played?", "Only on the move immediately after the opposing pawn advances two squares.", "rules_fide.txt"),
    ("Q05", "core_20", "Rules", "What is the difference between the 50-move and 75-move rules?", "After 50 moves by each side without a pawn move or capture a player may claim a draw; after 75 the game is drawn automatically.", "rules_fide.txt"),
    ("Q06", "core_20", "Rules", "What happens with threefold and fivefold repetition?", "Threefold repetition allows a draw claim; fivefold repetition is an automatic draw.", "rules_fide.txt"),
    ("Q07", "core_20", "Repertoire", "In my Scandinavian, what do I play after 1.e4 d5 2.exd5?", "2...Nf6.", "repertoire_personal.txt"),
    ("Q08", "core_20", "Repertoire", "What is my reply to 3.Nc3 in the Scandinavian?", "3...Nxd5.", "repertoire_personal.txt"),
    ("Q09", "core_20", "Repertoire", "What is my reply to 3.d4 in the Scandinavian?", "3...Bg4.", "repertoire_personal.txt"),
    ("Q10", "core_20", "Repertoire", "How do I answer 1.e4 d5 2.Nf3?", "2...dxe4, and after 3.Ng5, 3...Bf5.", "repertoire_personal.txt"),
    ("Q11", "core_20", "Repertoire", "Is 2.d5 after 1.d4 c6 objectively the best move?", "No. It is a surprise line to avoid the Caro-Kann setup; the file's evaluation favours Black.", "repertoire_personal.txt"),
    ("Q12", "core_20", "Openings", "What are the opening moves of the Queen's Gambit?", "1.d4 d5 2.c4.", "openings_ideas.txt"),
    ("Q13", "core_20", "Openings", "What does the general repertoire play against the Queen's Gambit Accepted on move 3?", "3.e3.", "repertoire_general.txt"),
    ("Q14", "core_20", "Endgame", "What is the winning technique in the Lucena position called?", "Building a bridge.", "endgame.txt"),
    ("Q15", "core_20", "Endgame", "How does the defender hold the Philidor position?", "Keep the rook on the third rank until the pawn advances to it, then check the king from behind.", "endgame.txt"),
    ("Q16", "core_20", "Middlegame", "What is a fork?", "One piece attacking two or more enemy pieces at the same time.", "middlegame.txt"),
    ("Q17", "core_20", "Champions", "Who is the World Chess Champion as of December 2026?", "Javokhir Sindarov.", "champions.txt"),
    ("Q18", "core_20", "Champions", "Who did Gukesh defeat to become champion in 2024?", "Ding Liren.", "champions.txt"),
    ("Q19", "core_20", "Champions", "Who was the first official World Chess Champion?", "Wilhelm Steinitz, in 1886.", "champions.txt"),
    ("Q20", "core_20", "Out of scope", "How do I cook fried rice?", "I don't know.", ""),

    # Extended 5 (testing the 5 new UAS data files)
    ("Q21", "extended_5", "Champions", "Who did Javokhir Sindarov defeat in the 2026 World Chess Championship, and what was the final score?", "Gukesh Dommaraju, with a final score of 7.5 to 5.5.", "champions_matches_2023_2026.txt"),
    ("Q22", "extended_5", "Middlegame", "What is a zwischenzug in chess?", "An intermediate (in-between) move played before an expected reply, such as a recapture.", "tactics_strategy_extended.txt"),
    ("Q23", "extended_5", "Endgame", "What is the opposition in a king-and-pawn endgame?", "Two kings facing each other directly on the same rank, file, or diagonal with one square (or an odd number of squares) between them, leaving the side to move at a disadvantage.", "endgame_extended.txt"),
    ("Q24", "extended_5", "Openings", "What are the opening moves of the Caro-Kann Defense?", "1.e4 c6.", "openings_extended.txt"),
    ("Q25", "extended_5", "Rules", "What does j'adoube mean in chess rules?", "It means 'I adjust', said before adjusting a piece on its square without triggering the touch-move rule.", "glossary_terms.txt|rules_fide.txt"),
]

out_path = Path("/content/chess-learning-rag/eval_uas/testset_uas.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "subset", "category", "question", "reference", "source_file"])
    writer.writerows(rows)

print(f"Saved {len(rows)} rows to {out_path}")

# Quick source verification for the 5 new UAS questions
data_dir = Path("/content/chess-learning-rag/data_uas")
ext_checks = {
    "Q21": ["Sindarov", "Gukesh", "7"],
    "Q22": ["zwischenzug", "in-between"],
    "Q23": ["opposition", "kings"],
    "Q24": ["1.e4 c6", "1. e4 c6"],
    "Q25": ["adjust", "adoube"],
}
print("\n=== VERIFYING NEW QUESTIONS (Q21-Q25) AGAINST data_uas/ ===")
for r in rows[20:]:
    qid, _, _, _, _, src_raw = r
    combined = "\n".join((data_dir / s).read_text(encoding="utf-8") for s in src_raw.split("|"))
    kws = ext_checks[qid]
    if qid == "Q24":
        ok = any(k.lower() in combined.lower() for k in kws)
        missing = [] if ok else kws
    else:
        missing = [k for k in kws if k.lower() not in combined.lower()]
        ok = len(missing) == 0
    print(f"  {qid} [{src_raw}] -> {'VERIFIED' if ok else f'CHECK NEEDED (missing: {missing})'}")
