# -*- coding: utf-8 -*-
"""Contrôle des nombres d'une réponse contre le texte des extraits (sans dépendance)."""

import re


def unverified_numbers(answer, facts):
    """Nombres de la réponse absents des extraits, dans l'ordre d'apparition.

    Le profil P01 (un chiffre inventé dans un contexte pourtant pertinent) n'est
    pas corrigeable par le seuil de retrieval ni par une paire de refus — la
    donnée existe ailleurs dans le corpus, le modèle la déplace. On signale donc
    toute valeur chiffrée de la réponse qui n'apparaît dans AUCUN extrait.

    Les en-têtes [Source … | qa_1041_part_0 | 0.839] et la ligne « Sources : … »
    sont exclus du contrôle : leurs identifiants sont des nombres comme les autres.
    """
    ctx_nums = set(re.findall(r"\d+", facts))
    bare = re.sub(r"qa_\d+_part_\d+", " ", answer)
    bare = re.sub(r"(?is)\n+\s*sources\s*:.*$", "", bare)
    ans_nums = re.findall(r"\d+(?:[.,]\d+)?", bare)
    return [n for n in ans_nums
            if not any(d in ctx_nums for d in re.findall(r"\d+", n))]
