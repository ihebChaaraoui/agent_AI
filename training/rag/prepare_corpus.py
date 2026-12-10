# -*- coding: utf-8 -*-
"""Sources brutes -> sowhen-rag/documents.json (format des fiches RAG).

Entrée : un JSONL, une ligne {"question": "…", "answer": "…"} par source.

    python training/rag/prepare_corpus.py data/raw/sources.jsonl sowhen-rag/documents.json
    python -m training.rag.build_index
    python -m training.rag.rag_admin check --query "Qui dirige SoWhen? ?"

Chaque source donne une ligne (`row_id`, à partir de 0) découpée en morceaux de
1 000 caractères au plus (`part_id`) : à une fin de paragraphe sans reprise si
possible, sinon à une fin de phrase en reprenant 150 caractères au début du
morceau suivant. `text` est construit comme dans rag_admin (`_text_for`).
Les sources vides ou en double sont écartées.

Ce script remplace documents.json en entier : les vecteurs doivent ensuite être
recalculés (build_index), et l'empreinte du jeu SFT change (recapturer).
"""

import json
import re
import sys
from pathlib import Path

MAX_CHARS, OVERLAP = 1000, 150


def clean(text):
    text = re.sub(r"<[^>]+>", " ", text)       # restes de HTML
    text = re.sub(r"[ \t]+", " ", text)         # espaces multiples
    text = re.sub(r"\n{3,}", "\n\n", text)      # lignes vides en trop
    return text.strip()


def split(text, size=MAX_CHARS, overlap=OVERLAP):
    """Morceaux de `size` caractères au plus. Coupe à une fin de paragraphe
    sans chevauchement si possible, sinon à une fin de phrase avec `overlap`
    caractères repris au début du morceau suivant."""
    parts, start = [], 0
    while len(text) - start > size:
        window = text[start:start + size]
        cut = window.rfind("\n\n")
        if cut > size // 2:                     # fin de paragraphe : pas de reprise
            parts.append(window[:cut].strip())
            start += cut + 2
            continue
        cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
        end = cut + 1 if cut > size // 2 else size
        parts.append(window[:end].strip())
        start += max(end - overlap, 1)
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def build(rows):
    """Lignes {"question", "answer"} -> liste de fiches documents.json."""
    docs, seen, row_id = [], set(), 0
    for row in rows:
        q, a = clean(row["question"]), clean(row["answer"])
        if not q or not a or (q, a) in seen:   # vide ou doublon
            continue
        seen.add((q, a))
        for part_id, chunk in enumerate(split(a)):
            docs.append({
                "id": f"qa_{row_id}_part_{part_id}",
                "question": q,
                "content": chunk,
                "text": f"Question associée : {q}\nRéponse / extrait : {chunk}",
                "row_id": row_id,
                "part_id": part_id,
            })
        row_id += 1
    return docs, row_id


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        sys.exit(__doc__)
    src, dst = Path(argv[0]), Path(argv[1])
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    docs, n_rows = build(rows)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{n_rows} sources -> {len(docs)} fiches : {dst}")


if __name__ == "__main__":
    main()
