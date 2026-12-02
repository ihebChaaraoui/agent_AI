# -*- coding: utf-8 -*-
"""Mesure l'effet d'une reformulation de requete sur les questions de liste.

Objectif : pour « clients » et « technos », savoir si une variante de requete
(terme du corpus, expansion d'abreviation) fait entrer les chunks de preuve dans
le top 7, sans toucher au seuil 0.61 ni a l'index.
"""
from pathlib import Path

from sowhen import rag

OUT = Path(__file__).with_name("_probe_intent.txt")

EVID_CLIENTS = ["qa_77_part_11", "qa_470_part_0", "qa_495_part_0", "qa_49_part_0",
                "qa_313_part_0", "qa_39_part_1", "qa_53_part_0", "qa_355_part_0"]
EVID_TECHNOS = ["qa_124_part_0", "qa_1361_part_0", "qa_27_part_0"]

QUERIES = [
    ("clients/plain", "Quels sont les clients de SoWhen ?", EVID_CLIENTS),
    ("clients/qui", "Qui sont les clients de SoWhen?", EVID_CLIENTS),
    ("clients/cas-clients", "Quels sont les cas clients de SoWhen ?", EVID_CLIENTS),
    ("clients/marques", "Quelles marques et entreprises SoWhen? accompagne-t-il ?", EVID_CLIENTS),
    ("technos/argot", "Quelles sont les technos de SoWhen ?", EVID_TECHNOS),
    ("technos/complet", "Quelles sont les technologies de SoWhen ?", EVID_TECHNOS),
    ("technos/maitrise", "Quelles technologies SoWhen? utilise-t-il ?", EVID_TECHNOS),
]

index, docs = rag.load_rag()
embedder = rag.get_embedder()
pos = {d["id"]: i for i, d in enumerate(docs)}

lines = [f"fragments={len(docs)} top_k=7 seuil=0.61"]


def cos_top(question, k=7):
    hits = rag.retrieve(question, embedder, index, docs, top_k=k)
    return hits


for name, q, evid in QUERIES:
    lines.append(f"\n=== {name} | {q}")
    hits = cos_top(q)
    ids = [h["id"] for h in hits]
    lines.append(f"  top1 cos={hits[0]['cos']:.3f} score={hits[0]['score']:.3f} {hits[0]['id']}")
    lines.append("  top7: " + ", ".join(f"{h['id']}({h['cos']:.3f})" for h in hits))
    lines.append(f"  preuves dans top7 : {sum(1 for e in evid if e in ids)}/{len(evid)}")
    # rang des preuves sur tout l'index (cospur, sans bonus)
    qv = embedder.encode([q], normalize_embeddings=True).astype("float32")[0]
    import numpy as np
    sims = np.maximum(index["full"] @ qv, index["content"] @ qv)
    order = np.argsort(-sims)
    rank = {int(i): r + 1 for r, i in enumerate(order)}
    best_cos = float(max(sims[pos[e]] for e in evid if e in pos))
    lines.append(f"  meilleure cos preuve={best_cos:.3f}")
    lines.append("  rangs preuves: " + ", ".join(
        f"{e}=#{rank[pos[e]]}({sims[pos[e]]:.3f})" for e in evid if e in pos))

OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("ok", OUT)
