# -*- coding: utf-8 -*-
"""Routage et garde-fous de `answer_one`, hors ligne (génération bouchonnée).

Les tests de route passent par `sowhen.sft.pipeline.Pipeline` : le vrai
`answer_one`, sans serveur. Ils demandent l'index RAG et l'embedder locaux
(`sowhen-rag/`, `models/`) et sont sautés sans eux. Les autres tests ne portent
que sur des fonctions pures.

    python -m pytest tests/test_routes.py
"""

import pytest

from sowhen import chat_gguf as c


def U(text):
    return {"role": "user", "content": text}


def A(text):
    return {"role": "assistant", "content": text}


@pytest.fixture(scope="module")
def pipe():
    try:
        from sowhen.sft.pipeline import Pipeline
        return Pipeline()
    except Exception as e:      # index ou embedder absents (checkout sans modèles)
        pytest.skip(f"pipeline indisponible : {e}")


def capture(pipe, question, history=None, fr=None):
    cap = pipe.capture(question, history or [], fr=fr)
    return cap, cap["call"] or {}


# -- 1. secteur et fiche exacte en anglais et en japonais ------------------------

def test_sector_in_english(pipe):
    cap, call = capture(pipe, "What did you do for the automotive sector?",
                        fr="Qu'avez-vous réalisé pour le secteur automobile ?")
    assert cap["route"] == "sector"
    assert "Michelin" in cap["trace"]["sector"]
    assert call["lang"] == "en"
    assert "(Present what SoWhen? has done for" in call["question"] or \
        "(SoWhen? projects related to this sector" in call["question"]


def test_sector_in_japanese(pipe):
    cap, call = capture(pipe, "自動車業界ではどんな仕事をしましたか？",
                        fr="Qu'avez-vous réalisé dans le secteur automobile ?")
    assert cap["route"] == "sector"
    assert "Michelin" in cap["trace"]["sector"]
    assert call["question"].startswith("自動車業界ではどんな仕事をしましたか？")


def test_exact_record_in_english(pipe):
    cap, _ = capture(pipe, "Is SoWhen? Qualiopi certified?",
                     fr="SoWhen? est-il certifié Qualiopi ?")
    assert cap["route"] == "exact"


def test_quoted_title_is_not_a_sector(pipe):
    cap, _ = capture(pipe, 'Can you detail the SoWhen? project "3D Real-Time Immersive '
                     'Film "New Energy for Czechia"": goals, challenges and solution?')
    assert cap["route"] != "sector"


def test_client_name_in_title_keeps_its_sector():
    assert c._normalize(c._sector_text("au salon All for Content avec Ynov Campus")).split()[-2:] \
        == ["ynov", "campus"]


# -- 2. relances courtes, small talk, secteurs ------------------------------------

def test_followup_with_new_client(pipe):
    history = [U("Qu'avez-vous réalisé pour Michelin ?"),
               A("Pour Michelin, SoWhen? a conçu une expérience immersive.")]
    cap, call = capture(pipe, "Et pour Alstom ?", history)
    assert cap["route"] not in ("fixed:out_of_scope", None)
    assert call["question"] == "Qu'avez-vous réalisé pour Alstom ?"


@pytest.mark.parametrize("question", ["Où ?", "Et c'est où ?"])
def test_location_followup(pipe, question):
    history = [U("Vous avez des bureaux ?"), A("Oui, SoWhen? a des locaux.")]
    cap, call = capture(pipe, question, history)
    assert cap["route"] == "grounded"
    assert call["question"] == "Où est situé SoWhen ?"


@pytest.mark.parametrize("question", [
    "Merci, c'est sympa !", "Bonne soirée", "À bientôt", "Ça marche", "Pas mal",
    "Merci pour les infos", "Enchanté", "Parfait, bonne continuation",
    "Je reviendrai vers vous", "Je vais réfléchir", "Thank you so much!",
    "Have a nice day", "See you", "Good morning", "Nice, thanks!", "How are you?"])
def test_small_talk(pipe, question):
    cap, _ = capture(pipe, question)
    assert cap["route"] == "smalltalk"


@pytest.mark.parametrize("question", [
    "te qui", "te qui ?", "tes qui", "t qui ?", "t ki", "salut, te qui ?",
    "vous êtes qui ?", "ki es-tu", "t'es qui ?"])
def test_who_are_you_written_fast(pipe, question):
    cap, _ = capture(pipe, question)
    assert cap["route"] == "smalltalk"


@pytest.mark.parametrize("question", [
    "C'est quoi un MetaHuman ?", "C'est quoi, un MetaHuman ?", "Qu'est-ce qu'un MetaHuman ?"])
def test_cased_corpus_name_finds_its_record(pipe, question):
    # Le corpus écrit une fois « (metahuman…) » en minuscules : MetaHuman reste
    # un nom, et sa fiche passe devant « Depuis quand SoWhen? existe-t-il… ».
    cap, call = capture(pipe, question)
    assert cap["route"] == "grounded"
    assert "metahuman" in " ".join(h["text"] for h in pipe.hits_of(call)[:3]).lower()


@pytest.mark.parametrize("question", [
    "Vous utilisez OptiTrack ?", "Vous utilisez ChatGPT ?"])
def test_cited_corpus_name_is_not_out_of_scope(pipe, question):
    # Nom rare, score faible (0,47) mais fiches qui le citent : réponse prudente.
    cap, _ = capture(pipe, question)
    assert cap["route"] == "cautious"


@pytest.mark.parametrize("question", [
    "qui dirige owhen", "qui dirige la boîte ?", "qui dirige l'entreprise",
    "qui a fondé l'agence ?", "qui dirige ?", "qui est le CEO ?",
    "c qui le patron de ta boite", "who founded the company?",
    # Mot de rôle absent de _SCOPE et des extraits (qui disent « CEO »).
    "qui est le pdg ?", "Qui est le patron ?", "Qui est le président ?",
    "who is the ceo", "who is the boss?", "who is the owner?"])
def test_role_question_about_sowhen_is_answered(pipe, question):
    # Posée à l'assistant du studio, une question de rôle sans autre nom (ou avec
    # « la boîte », une faute sur la marque) porte sur SoWhen?.
    cap, _ = capture(pipe, question)
    assert cap["route"] in ("exact", "grounded", "cautious")


@pytest.mark.parametrize("question", [
    "qui dirige Michelin ?", "qui est le CEO de Disney ?", "Who is the CEO of Disney?"])
def test_role_of_other_entity_still_fixed(pipe, question):
    cap, _ = capture(pipe, question)
    assert cap["route"] == "fixed:role"


@pytest.mark.parametrize("question", [
    "Vous travaillez avec Toyota ?", "c qui iheb", "qui est le pdg de Toyota ?",
    "who is the ceo of Apple?"])
def test_name_absent_from_corpus_still_refused(pipe, question):
    cap, _ = capture(pipe, question)
    assert cap["route"].startswith("fixed:")


@pytest.mark.parametrize("question", [
    "tu sais qui a fait le stand Michelin ?", "t'as qui comme clients ?"])
def test_qui_in_a_real_question_is_not_small_talk(pipe, question):
    cap, _ = capture(pipe, question)
    assert cap["route"] != "smalltalk"


def test_japanese_small_talk(pipe):
    cap, _ = capture(pipe, "ありがとうございます", fr="Merci beaucoup")
    assert cap["route"] == "smalltalk"


def test_how_it_works_is_a_question():
    assert c.classify("Comment ça marche, techniquement ?")[0] is False


def test_mobility_sector(pipe):
    cap, _ = capture(pipe, "Vous avez fait des projets dans la mobilité ?")
    assert cap["route"] == "sector"
    assert "Alstom" in cap["trace"]["sector"]


def test_own_school_is_not_the_education_sector(pipe):
    cap, call = capture(pipe, "Je suis dans une école de com, vous prenez des stagiaires ?")
    assert cap["route"] != "sector"
    assert call["question"] == "Comment postuler ou faire un stage chez SoWhen ?"


# -- 3. langue de la question -----------------------------------------------------

@pytest.mark.parametrize("text, lang", [
    ("C'est quoi The Wall of Shadows ?", "fr"),
    ("Comment les personnages de The Wall of Shadows interagissent-ils avec les passants ?", "fr"),
    ("Sur quelles plateformes le concert Welcome to The Other Side était-il diffusé ?", "fr"),
    ("Explain to me: Phygital and Virtual Reality (VR) communication system for HP", "en"),
    ("Have a nice day", "en"),
    ("Bye", "en"),
    ("Hello", "en"),
    ("Merci, au revoir", "fr"),
    ("s'il vous plaît, vos tarifs ?", "fr"),
    ("Is SoWhen? Qualiopi certified?", "en"),
])
def test_language(text, lang):
    assert c._language(text) == lang


# -- 4. réponse anglaise contenant des noms français ------------------------------

@pytest.mark.parametrize("answer", [
    "SoWhen? showcased it at CES 2024 in Las Vegas.",
    "The car raced at Le Mans and the perfume was La Prairie.",
    "The installation ran at Gare du Nord.",
])
def test_english_answer_with_french_names_is_kept(answer):
    assert not c._looks_french(answer)
    assert c.ensure_language(answer, "en") == answer      # aucune traduction


def test_french_answer_is_still_detected():
    assert c._looks_french("SoWhen? a conçu le stand pour Valeo.")


# -- 5. garde-fous des chiffres et des noms -----------------------------------------

FACTS = "L'événement a eu lieu le 21 novembre 2024 au Grand Palais."


def test_month_number_from_month_name():
    answer = "イベントは2024年11月21日に開催されました。"
    assert c.drop_unverified_figures(answer, FACTS) == (answer, [])


def test_other_month_number_still_rejected():
    assert c.drop_unverified_figures("イベントは2024年12月21日に開催されました。", FACTS)[1] == ["12"]


def test_bare_month_number_outside_a_date_still_rejected():
    text = "SoWhen? compte 11 salariés et beaucoup de projets en cours de route."
    assert c.drop_unverified_figures(text, FACTS)[1] == ["11"]


def test_name_guard_ignores_english_calendar_nationality_and_role_words():
    docs = [{"id": "x", "text": "SoWhen? a travaillé avec Valeo.", "question": ""}]
    ok = ("In September, on a Monday, the French studio's Creative Director met "
          "the actress.")
    answer, fixed = c._guard_names(ok + " Then Peugeot joined.", "SoWhen? Valeo", docs,
                                   "q", "en")
    assert answer == ok and not fixed


# -- 6. japonais direct : l'historique est transmis ---------------------------------

def test_japanese_followup_keeps_history(pipe):
    history = [U("SoWhen?はMichelinのために何をしましたか？"),
               A("SoWhen?はMichelinのために没入型の体験を制作しました。")]
    cap, call = capture(pipe, "どんな技術を使いましたか？", history,
                        fr="Quelles technologies avez-vous utilisées ?")
    assert call.get("history"), cap["route"]
