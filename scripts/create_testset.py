import csv
from pathlib import Path

rows = [
    ("Q01", "Rules", "When is castling not allowed?", "If the king or that rook has already moved, if pieces stand between them, or if the king is in check, crosses an attacked square, or lands on one.", "rules_fide.txt"),
    ("Q02", "Rules", "What is the touch-move rule?", "A player on the move who deliberately touches a piece must move or capture it if a legal move with it exists.", "rules_fide.txt"),
    ("Q03", "Rules", "What is the result of a stalemate?", "The game is drawn.", "rules_fide.txt"),
    ("Q04", "Rules", "When can en passant be played?", "Only on the move immediately after the opposing pawn advances two squares.", "rules_fide.txt"),
    ("Q05", "Rules", "What is the difference between the 50-move and 75-move rules?", "After 50 moves by each side without a pawn move or capture a player may claim a draw; after 75 the game is drawn automatically.", "rules_fide.txt"),
    ("Q06", "Rules", "What happens with threefold and fivefold repetition?", "Threefold repetition allows a draw claim; fivefold repetition is an automatic draw.", "rules_fide.txt"),
    ("Q07", "Repertoire", "In my Scandinavian, what do I play after 1.e4 d5 2.exd5?", "2...Nf6.", "repertoire_personal.txt"),
    ("Q08", "Repertoire", "What is my reply to 3.Nc3 in the Scandinavian?", "3...Nxd5.", "repertoire_personal.txt"),
    ("Q09", "Repertoire", "What is my reply to 3.d4 in the Scandinavian?", "3...Bg4.", "repertoire_personal.txt"),
    ("Q10", "Repertoire", "How do I answer 1.e4 d5 2.Nf3?", "2...dxe4, and after 3.Ng5, 3...Bf5.", "repertoire_personal.txt"),
    ("Q11", "Repertoire", "Is 2.d5 after 1.d4 c6 objectively the best move?", "No. It is a surprise line to avoid the Caro-Kann setup; the file's evaluation favours Black.", "repertoire_personal.txt"),
    ("Q12", "Openings", "What are the opening moves of the Queen's Gambit?", "1.d4 d5 2.c4.", "openings_ideas.txt"),
    ("Q13", "Openings", "What does the general repertoire play against the Queen's Gambit Accepted on move 3?", "3.e3.", "repertoire_general.txt"),
    ("Q14", "Endgame", "What is the winning technique in the Lucena position called?", "Building a bridge.", "endgame.txt"),
    ("Q15", "Endgame", "How does the defender hold the Philidor position?", "Keep the rook on the third rank until the pawn advances to it, then check the king from behind.", "endgame.txt"),
    ("Q16", "Middlegame", "What is a fork?", "One piece attacking two or more enemy pieces at the same time.", "middlegame.txt"),
    ("Q17", "Champions", "Who is the World Chess Champion as of December 2026?", "Javokhir Sindarov.", "champions.txt"),
    ("Q18", "Champions", "Who did Gukesh defeat to become champion in 2024?", "Ding Liren.", "champions.txt"),
    ("Q19", "Champions", "Who was the first official World Chess Champion?", "Wilhelm Steinitz, in 1886.", "champions.txt"),
    ("Q20", "Out of scope", "How do I cook fried rice?", "I don't know.", ""),
]

out_path = Path("/content/chess-learning-rag/eval/testset.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "category", "question", "reference", "source_file"])
    writer.writerows(rows)

print(f"Saved {len(rows)} rows to {out_path}")
