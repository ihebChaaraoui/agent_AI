# -*- coding: utf-8 -*-
"""Contrôle des nombres d'une réponse contre le texte des extraits (sans dépendance)."""

import re

# « 2 000 », « 130 000 € », « 1 200 000 » : séparateurs de milliers (espace,
# insécable, fine insécable). Le premier groupe a 1 à 3 chiffres, pour ne pas
# coller une année au nombre suivant (« en 2025 300 personnes »).
_THOUSANDS = re.compile(r"(?<![\d.,])\d{1,3}(?:[   ]\d{3})+(?![\d])")
_NUMBER = re.compile(
    r"(\d+(?:[.,]\d+)?)"
    r"(?:\s*(k|K|M|Md|Mds|mille|millions?|milliards?|million|billion)(?![A-Za-zÀ-ÿ]))?")
_MULT = {"k": 1e3, "K": 1e3, "mille": 1e3, "M": 1e6, "million": 1e6, "millions": 1e6,
         "Md": 1e9, "Mds": 1e9, "milliard": 1e9, "milliards": 1e9, "billion": 1e9}


def _join_thousands(text):
    return _THOUSANDS.sub(lambda m: re.sub(r"\D", "", m.group(0)), text)


def _values(raw, unit):
    """Valeurs possibles d'un nombre écrit : « 4,5 » est 4.5 ; « 130,000 » peut
    aussi être 130000 (écriture anglaise)."""
    mult = _MULT.get(unit or "", 1)
    out = set()
    if "," in raw or "." in raw:
        out.add(round(float(raw.replace(",", ".")) * mult, 6))
        if re.fullmatch(r"\d{1,3}[.,]\d{3}", raw):
            out.add(round(float(re.sub(r"\D", "", raw)) * mult, 6))
    else:
        out.add(round(float(raw) * mult, 6))
    return out


def _numbers(text):
    """[(texte du nombre, valeurs possibles)] dans l'ordre d'apparition."""
    text = _join_thousands(text)
    return [(m.group(0).strip(), _values(m.group(1), m.group(2)))
            for m in _NUMBER.finditer(text)]


def unverified_numbers(answer, facts):
    """Nombres de la réponse absents des extraits, dans l'ordre d'apparition.

    Le profil P01 (un chiffre inventé dans un contexte pourtant pertinent) n'est
    pas corrigeable par le seuil de retrieval ni par une paire de refus — la
    donnée existe ailleurs dans le corpus, le modèle la déplace. On signale donc
    toute valeur chiffrée de la réponse qui n'apparaît dans AUCUN extrait.

    La comparaison porte sur la valeur : « 50k », « 50 000 » et « 50000 € »
    désignent le même montant ; « 2,5 M » vaut 2 500 000.

    Les en-têtes [Source … | qa_1041_part_0 | 0.839] et la ligne « Sources : … »
    sont exclus du contrôle : leurs identifiants sont des nombres comme les autres.
    """
    known = set()
    for text, vals in _numbers(facts):
        known |= vals
        # « 450 millions de joueurs » : la réponse peut reprendre « 450 » seul.
        known |= _values(re.match(r"\d+(?:[.,]\d+)?", text).group(0), None)
    bare = re.sub(r"qa_\d+_part_\d+", " ", answer)
    bare = re.sub(r"(?is)\n+\s*sources\s*:.*$", "", bare)
    return [text for text, vals in _numbers(bare) if not vals & known]
