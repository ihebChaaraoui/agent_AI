# -*- coding: utf-8 -*-
"""Ajoute au RAG les fiches des clients/entités citées (Alstom, Disney, etc.).

Chaque réponse est une synthèse de passages déjà présents dans le corpus
(qa_522, qa_607, qa_419, qa_571, qa_29, qa_51, qa_173, qa_765, qa_39, qa_1010,
qa_1371, qa_572, qa_590, qa_376, qa_893, qa_50, qa_470, qa_545, qa_213,
qa_310, qa_381, qa_1022) : aucun rôle ni biographie inventés.
"""

import numpy as np

import rag_admin as A

NEW = [
    {
        "id": "client_alstom_note",
        "question": "Qui est Alstom chez SoWhen ?",
        "content": (
            "Alstom figure dans les données officielles de SoWhen? comme client "
            "partenaire. SoWhen? a créé pour Alstom « The Alstom's Virtual Showroom », "
            "un showroom virtuel unique en son genre : un monde virtuel temps réel et "
            "interactif de 4 km² réalisé sous Unreal Engine 5, à l'image d'Alstom. Le "
            "studio et Alstom ont aussi dévoilé « Into the Depot », le premier jeu "
            "Alstom créé dans Fortnite, lors du Unreal Fest d'EPIC à Prague, et ont "
            "co-organisé une table ronde sur le monde virtuel d'Alstom. Alstom est cité "
            "aux côtés de HP France comme cas client."
        ),
    },
    {
        "id": "client_disney_note",
        "question": "Qui est Disney chez SoWhen ?",
        "content": (
            "Disney (The Walt Disney Company France) figure dans les données "
            "officielles de SoWhen? comme client. Pour la sortie de la série Hawkeye "
            "sur Disney+, SoWhen? a créé un photobooth augmenté, immersif et "
            "interactif : le public s'immergeait dans le New York de la série et "
            "défiait sa précision au tir à l'arc avec une flèche virtuelle. SoWhen? a "
            "aussi réalisé « The Wall of Shadows », un dispositif événementiel "
            "phygital pour Disney+."
        ),
    },
    {
        "id": "client_melenchon_note",
        "question": "Qui est Jean-Luc Mélenchon chez SoWhen ?",
        "content": (
            "Jean-Luc Mélenchon, homme politique français, figure dans les données "
            "officielles de SoWhen? comme client : le 10 avril 2021, SoWhen? a réalisé "
            "en réalité virtuelle et virtual production son meeting virtuel live sur "
            "le thème de l'eau pour La France Insoumise, de la conception à la "
            "réalisation live."
        ),
    },
    {
        "id": "client_valeo_note",
        "question": "Qui est Valeo chez SoWhen ?",
        "content": (
            "Valeo figure dans les données officielles de SoWhen? comme client "
            "partenaire. SoWhen? a conçu la Valeo XR Experience, qui permet de "
            "manipuler virtuellement des produits avec des gestes naturels et de "
            "comparer un produit virtuel à un produit réel, ainsi qu'un univers "
            "virtuel interactif stylisé pour présenter les moteurs électriques de "
            "Valeo, dévoilé à l'IAA de Munich 2021. Valeo est cité aux côtés d'Alstom "
            "comme client partenaire au Unreal Fest 2024."
        ),
    },
    {
        "id": "client_michelin_note",
        "question": "Qui est Michelin chez SoWhen ?",
        "content": (
            "Michelin figure dans les données officielles de SoWhen? comme client. "
            "SoWhen? a réalisé pour Michelin le film VR 360° « MICHELIN Life "
            "Experience » présenté au salon de l'automobile de Francfort 2017 (Silver "
            "Halo Award), un film 3D pour le centenaire des 24 Heures du Mans sous "
            "Unreal Engine 5, et la maquette interactive Regen'Lab : un dispositif "
            "phygital avec univers 3D temps réel sous Unreal Engine et objets "
            "connectés créés sur mesure, autour des matériaux durables."
        ),
    },
    {
        "id": "client_hp_france_note",
        "question": "Qui est HP France chez SoWhen ?",
        "content": (
            "HP France figure dans les données officielles de SoWhen? comme client : "
            "SoWhen? a présenté son cas HP France sur Fortnite à VivaTech, et HP "
            "France est cité aux côtés d'Alstom comme cas client lors de l'Ynov'Day "
            "organisé avec Ynov Campus."
        ),
    },
    {
        "id": "client_flexis_note",
        "question": "Qui est Flexis chez SoWhen ?",
        "content": (
            "Flexis figure dans les données officielles de SoWhen? comme client : "
            "SoWhen? a créé le Flexis Virtual Universe, un univers virtuel 3D temps "
            "réel conçu pour révéler la nouvelle marque de logistique urbaine du "
            "dernier kilomètre. Le projet a été présenté avec Flexis au Unreal Fest "
            "Stockholm 2025, avec Yuliya Gubkina (Co-Creation Leader, Flexis) et "
            "Mohamed Marouene (CEO, SoWhen?) ; des MetaHumans ont été animés via une "
            "capture de mouvements markerless au studio Multivert."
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
    print(f"{len(todo)} fiche(s) client ajoutée(s), index "
          f"{np.vstack([emb, ev]).shape}")


if __name__ == "__main__":
    main()
