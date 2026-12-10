# -*- coding: utf-8 -*-
"""Préparation du corpus RAG : format des fiches, découpage, doublons."""

from training.rag.prepare_corpus import MAX_CHARS, build, split


def test_short_answer_is_one_card_in_rag_admin_format():
    docs, n = build([{"question": "Qui dirige SoWhen? ?",
                      "answer": "<p>Mohamed Marouene est le CEO.</p>"}])
    assert n == 1
    assert docs == [{
        "id": "qa_0_part_0", "question": "Qui dirige SoWhen? ?",
        "content": "Mohamed Marouene est le CEO.",
        "text": "Question associée : Qui dirige SoWhen? ?\n"
                "Réponse / extrait : Mohamed Marouene est le CEO.",
        "row_id": 0, "part_id": 0,
    }]


def test_duplicates_and_empty_sources_are_dropped():
    rows = [{"question": "Q ?", "answer": "R."}, {"question": "Q ?", "answer": "R."},
            {"question": "Vide ?", "answer": "<br>"}, {"question": "Autre ?", "answer": "S."}]
    docs, n = build(rows)
    assert n == 2
    assert [d["id"] for d in docs] == ["qa_0_part_0", "qa_1_part_0"]


def test_long_text_is_cut_at_sentences_with_overlap():
    text = " ".join(f"Phrase numéro {i} sur un projet Unreal Engine 5." for i in range(80))
    parts = split(text)
    assert len(parts) > 1
    assert all(len(p) <= MAX_CHARS for p in parts)
    assert all(p.endswith(".") for p in parts)
    for a, b in zip(parts, parts[1:]):
        assert a[-40:] in b                     # reprise de 150 caractères


def test_paragraph_break_is_preferred_without_overlap():
    text = "A" * 700 + ".\n\n" + "B" * 600 + "."
    assert split(text) == ["A" * 700 + ".", "B" * 600 + "."]
