# -*- coding: utf-8 -*-
"""Chargement des jeux d'évaluation et mise en forme du prompt RAG."""

import json


def load_eval(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def rag_user_prompt(question, context):
    return (f"Extraits officiels de SoWhen? :\n\n{context}\n\n"
            f"Question : {question}")
