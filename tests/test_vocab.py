# -*- coding: utf-8 -*-
"""Correction déterministe de l'orthographe d'après le corpus (sowhen/vocab.py).

Les tests unitaires tournent sur un petit corpus écrit ici ; les derniers
utilisent le vrai `sowhen-rag/documents.json` et la pipeline hors ligne.

    python -m pytest tests/test_vocab.py
"""

import pytest

from sowhen.vocab import Vocabulary, _distance

DOCS = [{"id": f"d{i}", "question": "", "text": t} for i, t in enumerate([
    "Le studio SoWhen? a réalisé une expérience pour Michelin avec des MetaHuman.",
    "Pour Michelin, SoWhen? a conçu un stand ; les MetaHuman y parlent.",
    "Avec Michelin et Alstom, SoWhen? travaille en réalité virtuelle.",
    "SoWhen? travaille aussi pour Alstom et pour Alstom Transport.",
    "Le casque VIVE et le casque VIVE Pro servent au studio ; VIVE est un casque.",
    "Contact : contact@sowhen.fr ou https://www.sowhen.fr/projets, et SoWhen? répond.",
    "Une vive émotion : la visite des MetaHuman de SoWhen? a plu à Alstom.",
] * 4)]


@pytest.fixture(scope="module")
def vocab():
    return Vocabulary(DOCS)


def test_distance():
    assert _distance("michlin", "michelin", 2) == 1
    assert _distance("alstmo", "alstom", 2) == 1          # transposition
    assert _distance("abcdef", "uvwxyz", 1) == 2           # borné à limit + 1


def test_brand_case_and_question_mark(vocab):
    assert vocab.fix_answer("Sowhen a conçu le stand.")[0] == "SoWhen? a conçu le stand."
    assert vocab.fix_answer("Le studio SOWHEN est à Paris.")[0] == "Le studio SoWhen? est à Paris."
    # « ? » déjà là (collé ou précédé d'une espace) : rien n'est ajouté.
    assert vocab.fix_answer("Que fait SoWhen? ici")[0] == "Que fait SoWhen? ici"
    assert vocab.fix_answer("Vous connaissez SoWhen ?") == ("Vous connaissez SoWhen ?", [])


def test_camel_case_name(vocab):
    assert vocab.fix_answer("Les Metahuman sont prêts.")[0] == "Les MetaHuman sont prêts."


def test_all_caps_acronyms_and_common_words_untouched(vocab):
    text = "Vive la VR, une vive émotion et un casque vive."
    assert vocab.fix_answer(text) == (text, [])


def test_urls_and_emails_untouched(vocab):
    text = "Écrivez à contact@sowhen.fr ou allez sur www.sowhen.fr/projets."
    assert vocab.fix_answer(text) == (text, [])


def test_typo_on_corpus_name(vocab):
    assert vocab.fix_question("Vous avez travaillé pour Michlin ?")[0] == \
        "Vous avez travaillé pour Michelin ?"
    assert vocab.fix_question("et pour alstoom ?")[0] == "et pour Alstom ?"
    assert vocab.fix_question("et pour Alstmo ?")[0] == "et pour Alstom ?"     # transposition
    assert vocab.fix_answer("SoWhen? a travaillé pour Michellin.")[0] == \
        "SoWhen? a travaillé pour Michelin."


@pytest.mark.parametrize("typo", ["owhen", "sowen", "sowhn", "sowhe", "swhen", "Sowehn"])
def test_brand_typo(vocab, typo):
    # La marque à une lettre près, quelle que soit l'initiale ou la longueur.
    assert vocab.fix_question(f"qui dirige {typo}")[0] == "qui dirige SoWhen?"


@pytest.mark.parametrize("text", ["when did you start?", "Owen a travaillé avec vous ?"])
def test_brand_lookalikes_untouched(vocab, text):
    assert vocab.fix_question(text) == (text, [])


def test_short_lowercase_word_is_not_a_name(vocab):
    # En minuscules, il faut 7 lettres : « alstmo » (6) peut être un mot ordinaire.
    assert vocab.fix_question("et pour alstmo ?") == ("et pour alstmo ?", [])


def test_url_followed_by_japanese_untouched(vocab):
    text = "sowhen.frのサイトはどこですか？"
    assert vocab.fix_question(text) == (text, [])


def test_word_ending_is_not_a_typo(vocab):
    # « Michelins » ne diffère de « Michelin » que par la terminaison.
    assert vocab.fix_question("les Michelins ?") == ("les Michelins ?", [])


def test_answer_keeps_names_from_the_question(vocab):
    # La personne parle de « Alstrom » : la réponse n'en fait pas « Alstom ».
    answer = "Je n'ai pas d'information sur Alstrom."
    assert vocab.fix_answer(answer, keep_from="Et Alstrom ?") == (answer, [])
    assert vocab.fix_answer(answer)[0] == "Je n'ai pas d'information sur Alstom."


def test_answer_typo_only_mid_sentence(vocab):
    # En début de phrase, la majuscule est grammaticale : pas de correction de nom.
    assert vocab.fix_answer("Michlin. Le stand est prêt.") == ("Michlin. Le stand est prêt.", [])


def test_unknown_word_far_from_any_name(vocab):
    assert vocab.fix_question("Parlez-moi de Renault") == ("Parlez-moi de Renault", [])


# -- vrai corpus ------------------------------------------------------------------

@pytest.fixture(scope="module")
def corpus_vocab():
    import json
    from sowhen import config
    path = config.RAG_DIR / "documents.json"
    if not path.exists():
        pytest.skip("sowhen-rag/documents.json absent")
    return Vocabulary(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("question, expected", [
    ("Sowhen est certifié qualopi ?", "SoWhen? est certifié Qualiopi ?"),
    ("What did you do for Alstrom?", "What did you do for Alstom?"),
    ("C'est quoi un metahumain ?", "C'est quoi un MetaHuman ?"),
])
def test_real_corpus_questions(corpus_vocab, question, expected):
    assert corpus_vocab.fix_question(question)[0] == expected


@pytest.mark.parametrize("text", [
    "Tell me about the wall, and contact us about it.",
    "vous avez des stats sur les ventes ?",             # pas « States »
    "t'étais aux Metadays ?",                          # pas « États »
    "Vive la réalité virtuelle et le jeu vidéo !",
    "Le Llama 3.2 tourne en temps réel sous Unreal Engine 5.",
])
def test_real_corpus_leaves_ordinary_text(corpus_vocab, text):
    assert corpus_vocab.fix_answer(text) == (text, [])
    assert corpus_vocab.fix_question(text) == (text, [])


def test_pipeline_routes_corrected_question():
    try:
        from sowhen.sft.pipeline import Pipeline
        pipe = Pipeline()
    except Exception as e:      # index ou embedder absents
        pytest.skip(f"pipeline indisponible : {e}")
    cap = pipe.capture("Vous avez travaillé pour Michlin ?", [])
    assert cap["trace"]["question_fixed"] == [("Michlin", "Michelin")]
    assert "Michelin" in (cap["call"] or {}).get("question", "")
