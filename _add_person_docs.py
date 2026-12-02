# -*- coding: utf-8 -*-
"""Ajoute au RAG les fiches des personnes/entités citées sans « Qui est X ? ».

Faits issus de qa_793/923/1197 (Fer Chan), qa_490 (Mathieu Pradat),
qa_523 (Yuliya Gubkina), qa_912 (LVMH/Livi) et qa_62 (Jeannette).
"""

import numpy as np

import rag_admin as A

NEW = [
    {
        "id": "person_virginie_ferret_note",
        "question": "Qui est Virginie Ferret-Courtel ?",
        "content": (
            "Virginie Ferret-Courtel est le vrai nom de Fer Chan, artiste peintre "
            "plasticienne qui travaille l'encre sur toile autour de l'univers "
            "équestre et du cheval. Influencée par les arts numériques, elle "
            "souhaitait aborder son art de façon immersive ; SoWhen? coproduit "
            "l'exposition Fer Chan Anima avec l'artiste et Richard Galano."
        ),
    },
    {
        "id": "person_mathieu_pradat_note",
        "question": "Qui est Mathieu Pradat ?",
        "content": (
            "Mathieu Pradat est l'auteur de « Rencontres », une expérience en "
            "réalité mixte coproduite par SoWhen? et La Prairie Productions."
        ),
    },
    {
        "id": "person_yuliya_gubkina_note",
        "question": "Qui est Yuliya Gubkina ?",
        "content": (
            "Yuliya Gubkina est Co-Creation Leader chez Flexis. Avec Mohamed "
            "Marouene, CEO de SoWhen?, elle a présenté au Unreal Fest Stockholm 2025 "
            "les coulisses de la création du Flexis Virtual Universe, l'univers "
            "virtuel de Flexis réalisé par SoWhen? sous Unreal Engine."
        ),
    },
    {
        "id": "entity_lvmh_note",
        "question": "Qui est LVMH ?",
        "content": (
            "LVMH est le groupe dont Livi est la muse 100 % virtuelle. SoWhen? a "
            "donné vie à Livi, nouveau visage de l'innovation technologique du "
            "groupe dévoilé à Viva Technologie 2022, grâce à la motion capture et "
            "au rendu sous Unreal Engine."
        ),
    },
    {
        "id": "person_jeannette_note",
        "question": "Qui est Jeannette ?",
        "content": (
            "Jeannette est l'actrice qui a prêté ses mouvements à Livi, la muse "
            "virtuelle de LVMH, en motion capture dans le studio de virtual "
            "production de SoWhen?."
        ),
    },
]


def main():
    docs, emb, emb_c = A._load()
    existing = {d.get("id") for d in docs}
    todo = [d for d in NEW if d["id"] not in existing]
    if not todo:
        print("fiches déjà présentes, rien à faire")
        return
    for d in todo:
        d["text"] = A._text_for(d)
        d["row_id"] = max((x.get("row_id") or 0) for x in docs) + 1
        d["part_id"] = 0
        docs.append(d)
    ev, evc = A._encode([d["text"] for d in todo], [d["content"] for d in todo])
    A._save(docs, np.vstack([emb, ev]), np.vstack([emb_c, evc]))
    print(f"{len(todo)} fiche(s) personne/entité ajoutée(s), index "
          f"{np.vstack([emb, ev]).shape}")


if __name__ == "__main__":
    main()
