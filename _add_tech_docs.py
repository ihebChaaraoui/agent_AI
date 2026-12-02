# -*- coding: utf-8 -*-
"""Ajoute des fiches technologies (IA/AI, VR, AR, IoT) au RAG et reconstruit l'index.

Les réponses sont des synthèses de faits déjà présents dans le corpus
(qa_99, qa_133, qa_84, qa_123, qa_36, qa_64, qa_106, qa_124, qa_67, qa_203,
qa_141, qa_893, qa_1366) : aucune information n'est inventée.
Les matrices existantes sont conservées ; seules 4 lignes sont ajoutées.
"""

import json
import shutil

import numpy as np

from sowhen import config

DOCS = config.RAG_DIR / "documents.json"
NPZ = config.RAG_DIR / "embeddings.npz"

NEW = [
    {
        "id": "tech_ia_note",
        "question": "C'est quoi l'IA (intelligence artificielle, AI) chez SoWhen ?",
        "content": (
            "Pour SoWhen?, l'IA (intelligence artificielle, AI) est un outil au "
            "service de l'humain : elle aide les équipes à créer plus efficacement et "
            "doit rester éthique et sans dérapage avant d'être intégrée aux "
            "applications vendues aux clients. Le studio privilégie des IA "
            "comportementales et scriptées, plus maîtrisées qu'une IA générative "
            "autonome. L'IA sert aussi aux mondes virtuels temps réel (systèmes "
            "procéduraux, environnements à grande échelle) et au programme de "
            "recherche Kaleïdoscope."
        ),
    },
    {
        "id": "tech_vr_note",
        "question": "C'est quoi la VR (réalité virtuelle) chez SoWhen ?",
        "content": (
            "La VR (réalité virtuelle) consiste pour SoWhen? à immerger le public dans "
            "des mondes 100 % virtuels. Le studio est reconnu comme pionnier de la "
            "réalité virtuelle ; il l'utilise pour des films et expériences immersives "
            "(par exemple Lifeline, 1er prix de la meilleure fiction 360° au festival "
            "Paris Court Devant), pour des expériences phygitales en magasin et pour "
            "représenter des lieux ou des situations réelles. La VR peut être combinée "
            "à l'AR, aux hologrammes et à la virtual production. Selon les projets, un "
            "casque n'est pas toujours nécessaire : pour l'expérience Enedis, l'écran "
            "placé devant la nacelle et le décor évolutif suffisaient à donner "
            "l'impression d'être véritablement sur la nacelle."
        ),
    },
    {
        "id": "tech_ar_note",
        "question": "C'est quoi l'AR (réalité augmentée) chez SoWhen ?",
        "content": (
            "Pour SoWhen?, l'AR (réalité augmentée) ajoute une couche virtuelle au "
            "monde physique : elle enrichit un lieu ou un objet réel avec des contenus "
            "3D, et se combine avec la VR pour créer des expériences phygitales et "
            "sensorielles. Exemple : l'application de simulation en réalité augmentée "
            "et mixte (XR) développée pour Safety Bus, en 3D temps réel, qui simule "
            "des situations d'urgence incendie dans le bureau des collaborateurs, avec "
            "le casque XR Elite et les Ultimate Trackers de HTC VIVE."
        ),
    },
    {
        "id": "tech_iot_note",
        "question": "C'est quoi l'IoT (objets connectés) chez SoWhen ?",
        "content": (
            "L'IoT (Internet of Things, objets connectés) désigne les objets physiques "
            "connectés que SoWhen? conçoit et intègre dans ses dispositifs. Le studio "
            "crée des objets connectés sur mesure pour ses maquettes et installations "
            "interactives : par exemple la maquette Regen'Lab et la maquette interactive "
            "pour Michelin comprennent un univers 3D interactif temps réel sous Unreal "
            "Engine, des objets connectés créés sur mesure, un système de mise en route "
            "automatisé et un dispositif disponible 7 jours sur 7. L'IoT fait partie, "
            "avec le machine learning, la VR, l'AR, l'IA et le big data, des technologies "
            "explorées par le programme de recherche Kaleïdoscope de Takolor."
        ),
    },
]


def main():
    docs = json.loads(DOCS.read_text(encoding="utf-8"))
    z = np.load(NPZ)
    emb = z["embeddings"].astype("float32")
    emb_c = z["embeddings_content"].astype("float32")
    assert len(docs) == len(emb) == len(emb_c)

    existing = {d["id"] for d in docs}
    todo = [d for d in NEW if d["id"] not in existing]
    if not todo:
        print("fiches déjà présentes, rien à faire")
        return

    next_row = max((d.get("row_id") or 0) for d in docs) + 1
    for i, d in enumerate(todo):
        d["text"] = f"Question associée : {d['question']}\nRéponse / extrait : {d['content']}"
        d["row_id"] = next_row + i
        d["part_id"] = 0

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(config.EMBEDDER_DIR), device="cpu")
    new_emb = model.encode([d["text"] for d in todo], normalize_embeddings=True).astype("float32")
    new_emb_c = model.encode([d["content"] for d in todo], normalize_embeddings=True).astype("float32")

    if not (config.RAG_DIR / "embeddings.npz.bak").exists():
        shutil.copyfile(NPZ, config.RAG_DIR / "embeddings.npz.bak")

    docs.extend(todo)
    emb = np.vstack([emb, new_emb])
    emb_c = np.vstack([emb_c, new_emb_c])
    np.savez_compressed(NPZ, embeddings=emb, embeddings_content=emb_c)
    DOCS.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(todo)} fiche(s) ajoutée(s), index {emb.shape}")


if __name__ == "__main__":
    main()
