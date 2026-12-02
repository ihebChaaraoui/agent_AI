# -*- coding: utf-8 -*-
"""Index RAG : chargement des embeddings, encodage des requêtes, recherche."""

import json
import re

import numpy as np

from . import config

# Embeddings précalculés (documents.json + embeddings.npz) : aucun GPU requis.

_ACCENT_FIXES = (
    (re.compile(r"\bpresente\b", re.IGNORECASE), "présente"),
    (re.compile(r"\bpresentation\b", re.IGNORECASE), "présentation"),
    (re.compile(r"\bsiege\b", re.IGNORECASE), "siège"),
    (re.compile(r"\bsociete\b", re.IGNORECASE), "société"),
    (re.compile(r"\bequipe\b", re.IGNORECASE), "équipe"),
    (re.compile(r"\brealisation\b", re.IGNORECASE), "réalisation"),
    (re.compile(r"\brealisations\b", re.IGNORECASE), "réalisations"),
    (re.compile(r"\bexperience\b", re.IGNORECASE), "expérience"),
    (re.compile(r"\bexperiences\b", re.IGNORECASE), "expériences"),
    (re.compile(r"\bdecris\b", re.IGNORECASE), "décris"),
    (re.compile(r"\bsowhen\??", re.IGNORECASE), "SoWhen?"),
)

_OVERVIEW_RE = re.compile(
    r"^(?:.*?\b(?:présente(?:-moi)?|présentation|parle(?:-moi)?|décris(?:-moi)?|"
    r"explique(?:-moi)?|qui est|c['’ ]est quoi|qu['’ ]est[- ]ce que)\b.*?\bSoWhen\?"
    r"|SoWhen\?\s*c['’ ]est quoi\b)",
    re.IGNORECASE,
)

_SPECIFIC_TOPIC_RE = re.compile(
    r"\b(?:client|clients|dirigeant|dirigeants|fondateur|adresse|siège|montreuil|"
    r"formation|uefn|fortnite|multivert|studio|prix|tarif|recrutement|stage|projet|"
    r"alstom|valeo|michelin|disney|edf|flexis|arte|hp)\b",
    re.IGNORECASE,
)

# Sigles courts (IA, VR, AR, IoT) : l'embedding ne les rattache pas assez aux
# fiches dédiées. Pour une question de définition, on ajoute une variante
# explicite ; hors question de définition, on n'ajoute rien (sinon « j'ai mal
# à la tête » hériterait de la fiche IA).
_DEF_QUESTION = re.compile(
    r"\b(?:c['’ ]?est quoi|qu['’ ]?est[- ]?ce|c est quoi|quoi|explique|d[ée]fini|"
    r"pr[ée]sente|parle|r[ôo]le|utilise)\b",
    re.IGNORECASE,
)
# Tournures anglaises et japonaises de définition, pour les sigles ci-dessous.
_DEF_QUESTION_INTL = re.compile(
    r"\bwhat(?:['’ ]?s|\s+is|\s+are)\b|\bdefine\b|\bexplain\b|\btell me about\b"
    r"|とは|何ですか|教えて",
    re.IGNORECASE,
)
_OVERVIEW_INTL = re.compile(
    r"(?:\bsowhen\b.*(?:とは|何ですか|教えて)|(?:とは|何ですか).*\bsowhen\b"
    r"|\b(?:tell me about|what is|what s|who is|present|describe|explain)\b"
    r".*\b(?:sowhen|the studio|the company)\b)",
    re.IGNORECASE,
)
_TECH_VARIANTS = (
    (re.compile(r"(?<![a-z])(?:ia|ai|intelligence artificielle)(?![a-z])",
                re.IGNORECASE),
     "C'est quoi l'intelligence artificielle IA et AI de SoWhen ?"),
    (re.compile(r"(?<![a-z])(?:vr|r[ée]alit[ée] virtuelle)(?![a-z])",
                re.IGNORECASE),
     "C'est quoi la réalité virtuelle VR de SoWhen ?"),
    (re.compile(r"(?<![a-z])(?:ar|r[ée]alit[ée] augment[ée]e)(?![a-z])",
                re.IGNORECASE),
     "C'est quoi la réalité augmentée AR de SoWhen ?"),
    (re.compile(r"(?<![a-z])(?:iot|objets connect[ée]s)(?![a-z])",
                re.IGNORECASE),
     "C'est quoi l'IoT objets connectés de SoWhen ?"),
)


def _query_variants(question):
    """Normalise les accents/casse usuels et décompose les demandes générales sur SoWhen?."""
    norm = question.strip()
    for pat, repl in _ACCENT_FIXES:
        norm = pat.sub(repl, norm)

    variants = [question]
    if norm and norm not in variants:
        variants.append(norm)

    if ((_OVERVIEW_RE.search(norm) or _OVERVIEW_INTL.search(question))
            and not _SPECIFIC_TOPIC_RE.search(norm)):
        for q in (
            "Qu'est-ce que SoWhen ?",
            "Depuis quand SoWhen? existe-t-il et quelle est son ambition ?",
            "Que fait SoWhen? pour ses clients ?",
            "Qui dirige SoWhen? ?",
        ):
            if q not in variants:
                variants.append(q)

    if _DEF_QUESTION.search(norm) or _DEF_QUESTION_INTL.search(norm):
        for rx, q in _TECH_VARIANTS:
            if rx.search(norm) and q not in variants:
                variants.append(q)
    return variants


def load_rag():
    docs = json.loads((config.RAG_DIR / "documents.json").read_text(encoding="utf-8"))
    z = np.load(config.RAG_DIR / "embeddings.npz")
    emb = {
        "full": z["embeddings"].astype("float32"),
        "content": z["embeddings_content"].astype("float32"),
    }
    return emb, docs


def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(str(config.EMBEDDER_DIR), device="cpu")


def retrieve(question, embedder, emb, docs, top_k=7):
    variants = _query_variants(question)
    qvs = embedder.encode(variants, normalize_embeddings=True).astype("float32")
    sims = np.maximum(emb["full"] @ qvs.T, emb["content"] @ qvs.T).max(axis=1)
    order = np.argsort(-sims)[:top_k]
    hits = []
    for i in order:
        d = docs[int(i)]
        cos = float(sims[int(i)])
        hits.append({"id": d["id"], "text": d["text"], "cos": cos, "score": cos})
    return hits
