"""Correction de la question par le modèle de base (chat_gguf.correct_question).

Le modèle est remplacé par un bouchon : on teste le garde-fou de sens
(same_meaning), les cas où l'on n'appelle pas le modèle, et le branchement dans
answer_one (la question corrigée sert au routage, à la recherche et au modèle).
"""
import pytest

from sowhen import chat_gguf as c
from sowhen import config


@pytest.fixture(autouse=True)
def _fresh_cache():
    c._CORRECTED.clear()
    yield
    c._CORRECTED.clear()


@pytest.mark.parametrize("original, corrected", [
    ("te qui", "Tu es qui ?"),
    ("vs fet koi pr michelin ?", "Vous faites quoi pour Michelin ?"),
    ("cmb sa coute une borne vr", "Combien ça coûte, une borne VR ?"),
    ("vous avez deja travailler avec alstom", "Vous avez déjà travaillé avec Alstom ?"),
    ("est ce que vous fait des jeu en realiter augmenter",
     "Est-ce que vous faites des jeux en réalité augmentée ?"),
    ("vous n'avez jamais bosser pour renault ?", "Vous n'avez jamais bossé pour Renault ?"),
    ("pk choisir sowhen", "Pourquoi choisir SoWhen ?"),
    ("c koi un MetaHuman", "C'est quoi, un MetaHuman ?"),
    ("c koi un MetaHuman", "Qu'est-ce qu'un MetaHuman ?"),
    ("who r ur clients", "Who are your clients?"),
    ("how much cost a vr experience", "How much does a VR experience cost?"),
])
def test_faithful_corrections_pass(original, corrected):
    assert c.same_meaning(original, corrected) == (True, "")


@pytest.mark.parametrize("original, corrected, why", [
    ("ca 2025 de sowhen ?", "C'est en 2025 pour SoWhen ?", "sigle"),
    ("c koi un MetaHuman", "C'est un MetaHuman ?", "interrogatif"),
    ("pk choisir sowhen", "Peut-on choisir SoWhen ?", "interrogatif"),
    ("le rh de sowhen c qui", "Le RH de SoWhen, c'est quoi ?", "interrogatif"),
    ("how much cost a vr experience", "Combien coûte une expérience VR ?", "retiré"),
    ("wat do u do 4 events", "What do you do for events?", "chiffres"),
    ("vous avez bossé avec renault ?", "Vous n'avez pas bossé avec Renault ?", "négation"),
    ("vous avez bossé avec renault ?", "Vous avez bossé avec Peugeot ?", "nom"),
    ("vous faites de liot ?", "Vous faites du littératif ?", "mot ajouté"),
    ("prix stand", "Quel est le prix d'un stand ?\nEt d'une borne ?", "lignes"),
    ("prix stand", "Le prix d'un stand de salon pour une entreprise du CAC 40 en "
                   "France et en Europe, livraison comprise ?", "longueur"),
])
def test_meaning_changes_rejected(original, corrected, why):
    ok, reason = c.same_meaning(original, corrected)
    assert not ok and why in reason


def _stub(monkeypatch, reply):
    calls = []

    def base_chat(payload):
        calls.append(payload)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(c, "_base_chat", base_chat)
    monkeypatch.setattr(config, "CORRECT_QUESTIONS", True)
    return calls


def test_correction_kept(monkeypatch):
    calls = _stub(monkeypatch, "Vous faites quoi pour Michelin ?")
    assert c.correct_question("vs fet koi pr michelin", "fr") == (
        "Vous faites quoi pour Michelin ?", True)
    assert c.correct_question("vs fet koi pr michelin", "fr")[1]   # cache
    assert len(calls) == 1
    assert calls[0]["temperature"] == 0


def test_unfaithful_correction_dropped(monkeypatch):
    _stub(monkeypatch, "C'est en 2025 pour SoWhen ?")
    assert c.correct_question("ca 2025 de sowhen ?", "fr") == ("ca 2025 de sowhen ?", False)


def test_english_gets_english_prompt(monkeypatch):
    calls = _stub(monkeypatch, "Who are your clients?")
    c.correct_question("who r ur clients", "en")
    assert "English" in calls[0]["messages"][0]["content"]


@pytest.mark.parametrize("text, lang, known", [
    ("Vos clients ?", "fr", {"vos", "clients"}),          # déjà propre
    ("仕事は何ですか", "ja", set()),                        # japonais : traduit, pas corrigé
    ("  ", "fr", set()),
    ("x" * 400, "fr", set()),                               # trop long
])
def test_model_not_called(monkeypatch, text, lang, known):
    calls = _stub(monkeypatch, "IGNORÉ")
    assert c.correct_question(text, lang, known) == (text, False)
    assert calls == []


def test_switched_off(monkeypatch):
    calls = _stub(monkeypatch, "IGNORÉ")
    monkeypatch.setattr(config, "CORRECT_QUESTIONS", False)
    assert c.correct_question("vs fet koi", "fr") == ("vs fet koi", False)
    assert calls == []


def test_server_down_keeps_question(monkeypatch):
    _stub(monkeypatch, ConnectionError("refusé"))
    assert c.correct_question("vs fet koi", "fr") == ("vs fet koi", False)


def test_answer_one_routes_on_corrected_question(monkeypatch):
    """La question corrigée choisit la route et la recherche, et c'est elle
    que lit le modèle."""
    from sowhen.sft.pipeline import Pipeline
    pipe = Pipeline()
    question = "kel stand vs avé fé pr michlin ?"
    fixed = "Quel stand vous avez fait pour Michelin ?"
    seen = {}

    def correct(text, lang, known=frozenset()):
        seen["in"] = text
        return fixed, True

    monkeypatch.setattr(c, "correct_question", correct)
    # Le pipeline SFT coupe la correction : on la remet en passant par le bouchon.
    monkeypatch.setattr(config, "CORRECT_QUESTIONS", True)
    cap = pipe.capture(question, [])
    assert seen["in"] == "kel stand vs avé fé pr Michelin ?"    # vocab avant correction
    assert cap["trace"]["question_corrected"] == fixed
    assert cap["trace"]["q_work"] == fixed
    assert cap["route"] not in ("fixed:out_of_scope", "smalltalk")
    assert "kel" not in cap["call"]["question"]
