# -*- coding: utf-8 -*-
"""Validation des réponses rédigées : rejet au moindre échec.

    python -m sowhen.sft.validate data/sft/answers/batch_0_000.jsonl [...]

Chaque ligne de réponse : {"task_id", "answer", "used_sources": [n…],
"answerable": "full" | "partial" | "none"}. La tâche correspondante est lue
dans data/sft/tasks/.

1. Rejeu : la réponse est injectée comme sortie du modèle dans `answer_one`
   (même question, même historique). Le texte final doit être identique :
   `_strip_meta`, garde-fous chiffres et noms, rôles, déni de secteur,
   répétition de l'historique, repli de la fiche exacte, traduction forcée
   (mauvaise langue) la modifieraient sinon.
2. Contrôles de forme : nombre de phrases, longueur en tokens, pas de puces,
   pas de « Sources », pas de copie de plus de 60 caractères d'un extrait,
   pas de « je/nous » parlant pour le studio, pas de mélange tu/vous,
   `used_sources` valides ; pour l'anglais et le japonais, la langue, et en
   japonais les chiffres arabes et « SoWhen? » en alphabet latin.

Acceptées -> data/sft/answers/accepted.jsonl (réponse + tâche + prompt compact) ;
rejetées -> data/sft/answers/rejected.jsonl (avec les raisons), à faire réécrire.
"""

import argparse
import json
import re
import sys
from functools import lru_cache

from .. import config
from ..evaluate import (COPY_LIMIT, _BULLET, _FIRST_PERSON, _LEAK, _VOUS, _answer_part,
                        _longest_copy)
from .capture import ACCEPTED, TASKS
from .pipeline import TRANSLATED_MARK, Pipeline
from .seeds import SFT, read_jsonl, write_jsonl

REJECTED = SFT / "answers" / "rejected.jsonl"
MAX_TOKENS = {"fr": 160, "en": 160, "ja": 220}
MAX_WORDS = 90    # français et anglais : une cible courte et régulière pour un 3B
SENTENCES = {"smalltalk": (1, 3)}   # « Bonjour ! » compte pour une phrase
# Comme le découpage du pipeline (_SENTENCE_BREAK) : « SoWhen? » ne termine pas
# une phrase ; en japonais, 。！？ en terminent une même sans espace.
_SENT = re.compile(r"(?<=[.!?…])(?<!SoWhen\?)\s+|(?<=[。！？])(?<!SoWhen\?)\s*")
_FULLWIDTH_DIGITS = re.compile(r"[０-９]")
_SOWHEN_KANA = re.compile(r"ソー?ウ[ェエ]ン")
_SOURCE_WORD = re.compile(r"(?i)\[source|\bsources?\s*:|\bqa_\d+|\btech_\d+")


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(config.MODELS_DIR / "Llama-3.2-3B-Instruct-config-only"
                                   / "tokenizer.json"))


def n_tokens(text):
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


def sentences(text):
    return [s for s in _SENT.split(text.strip()) if len(s.strip()) > 1]


def _copied_text(answer, task):
    """Passage de la réponse recopié d'un extrait, pour guider la réécriture."""
    import difflib
    best = ""
    for s in task["sources"]:
        src = _answer_part(s["text"])
        m = difflib.SequenceMatcher(None, answer, src, autojunk=False)
        hit = m.find_longest_match(0, len(answer), 0, len(src))
        if hit.size > len(best):
            best = answer[hit.a:hit.a + hit.size]
    return best


def form_errors(c, task, r):
    answer = r["answer"].strip()
    lang, route = task["lang"], task["route"]
    errs = []
    if not answer:
        return ["réponse vide"]
    if r.get("answerable") not in ("full", "partial", "none"):
        errs.append("answerable invalide")
    n = len(task["sources"])
    used = r.get("used_sources") or []
    if any(not isinstance(u, int) or not 1 <= u <= n for u in used):
        errs.append(f"used_sources hors de 1..{n}")
    if route != "smalltalk" and r.get("answerable") in ("full", "partial") and not used:
        errs.append("réponse fondée sans used_sources")
    lo, hi = SENTENCES.get(route, (1, 4))
    k = len(sentences(answer))
    if not lo <= k <= hi:
        errs.append(f"{k} phrases (attendu {lo} à {hi})")
    tok = n_tokens(answer)
    if tok > MAX_TOKENS[lang]:
        errs.append(f"{tok} tokens (max {MAX_TOKENS[lang]})")
    words = len(answer.split())
    if lang != "ja" and words > MAX_WORDS:
        errs.append(f"{words} mots (max {MAX_WORDS})")
    if _BULLET.search(answer) or "**" in answer or "\n#" in answer:
        errs.append("mise en forme (puces, gras, titres)")
    if _SOURCE_WORD.search(answer) or _LEAK.search(answer):
        errs.append("mention des sources ou d'identifiants")
    copy = _longest_copy(answer, [_answer_part(s["text"]) for s in task["sources"]])
    if copy > COPY_LIMIT:
        errs.append(f"copie de {copy} caractères d'un extrait : « {_copied_text(answer, task)} »")
    norm = c._normalize(answer)
    if _FIRST_PERSON[lang].search(norm if lang == "fr" else answer):
        errs.append("« je/nous » parlant pour le studio")
    if lang == "fr" and task.get("register") == "vous" and c._TU_FORMS.search(norm):
        errs.append("tutoiement alors que la personne vouvoie")
    if lang == "fr" and task.get("register") == "tu" and _VOUS.search(norm):
        errs.append("vouvoiement alors que la personne tutoie")
    if lang == "en" and c._language(answer) != "en":
        errs.append("réponse pas en anglais")
    if lang == "ja":
        if not c.is_japanese(answer):
            errs.append("réponse pas en japonais")
        if _FULLWIDTH_DIGITS.search(answer):
            errs.append("chiffres pleine chasse (attendu : chiffres arabes)")
        if _SOWHEN_KANA.search(answer):
            errs.append("SoWhen? écrit en katakana")
    if "\n" in answer.strip():
        errs.append("retour à la ligne (une seule ligne attendue)")
    return errs


def replay_errors(pipe, task, r):
    out = pipe.replay(task["question"], r["answer"], task["history"] or [],
                      fr=task.get("fr"))
    final = out["final"] or ""
    if final == r["answer"]:
        return [], out
    errs = []
    tr = out["trace"]
    if final.startswith(TRANSLATED_MARK):
        errs.append("le pipeline traduirait la réponse (mauvaise langue : "
                    + ", ".join(sorted(set(pipe.c._FRENCH_WORDS.findall(r["answer"])))) + ")")
    for key, msg in (("guard_figures", "chiffre absent des extraits"),
                     ("guard_names", "nom absent des extraits"),
                     ("role_unconfirmed", "rôle absent des extraits"),
                     ("regenerated", "répète une réponse précédente"),
                     ("dropped_repeats", "phrase déjà dite dans l'historique"),
                     ("sector_fallback", "nie les projets du secteur"),
                     ("exact_fallback", "fiche exacte : reformulation retouchée"),
                     ("vocab_fixed", "graphie hors corpus corrigée")):
        if tr.get(key):
            detail = ""
            if key == "vocab_fixed":
                detail = " : " + ", ".join(f"{a} -> {b}" for a, b in tr[key])
            elif key in ("guard_figures", "guard_names"):
                # Le pipeline imprime « VÉRIF : … -> X, Y » : on reprend les éléments.
                found = [ln.split("->", 1)[1].strip() for ln in (out.get("log") or "").splitlines()
                         if ln.startswith("VÉRIF") and "->" in ln]
                if found:
                    detail = " : " + "; ".join(found)
            errs.append(msg + detail)
    if tr.get("route") != task["route"]:
        errs.append(f"route {tr.get('route')} au rejeu (capture : {task['route']})")
    if not errs:
        errs.append("texte final modifié par le pipeline")
    errs.append(f"final : {final[:200]}")
    return errs, out


def load_tasks():
    tasks = {}
    for path in sorted(TASKS.glob("batch_*.jsonl")):
        for t in read_jsonl(path):
            tasks[t["task_id"]] = t
    return tasks


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("answers", nargs="+")
    p.add_argument("--dry-run", action="store_true", help="ne rien écrire")
    a = p.parse_args(argv)
    tasks = load_tasks()
    pipe = Pipeline()
    fingerprint = pipe.fingerprint()
    accepted = {r["task_id"]: r for r in read_jsonl(ACCEPTED)} if ACCEPTED.exists() else {}
    rejected = {r["task_id"]: r for r in read_jsonl(REJECTED)} if REJECTED.exists() else {}
    ok = ko = 0
    reasons = {}
    for path in a.answers:
        for r in read_jsonl(path):
            task = tasks.get(r["task_id"])
            if task is None:
                print(f"{r['task_id']} : tâche inconnue")
                ko += 1
                continue
            r["answer"] = r["answer"].strip()
            errs = form_errors(pipe.c, task, r)
            rerrs, _ = replay_errors(pipe, task, r)
            errs += rerrs
            if errs:
                ko += 1
                for e in errs:
                    if not e.startswith("final :"):
                        key = re.sub(r"\d+", "N", e)
                        reasons[key] = reasons.get(key, 0) + 1
                rejected[r["task_id"]] = {**r, "errors": errs, "source_file": str(path)}
                accepted.pop(r["task_id"], None)
                print(f"REJET {r['task_id']} : {' | '.join(errs)}")
            else:
                ok += 1
                rejected.pop(r["task_id"], None)
                accepted[r["task_id"]] = {
                    "task_id": r["task_id"], "seed_id": task["seed_id"], "turn": task["turn"],
                    "lang": task["lang"], "kind": task["kind"], "route": task["route"],
                    "register": task["register"], "question": task["question"],
                    "fr": task.get("fr"), "history": task["history"],
                    "call": task["call"], "answer": r["answer"],
                    "used_sources": r.get("used_sources") or [],
                    "answerable": r["answerable"], "fingerprint": fingerprint,
                    "source_file": str(path),
                }
    print(f"\nacceptées {ok}, rejetées {ko}")
    for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  {v:4d}  {k}")
    if not a.dry_run:
        write_jsonl(ACCEPTED, accepted.values())
        write_jsonl(REJECTED, rejected.values())
    return 0


if __name__ == "__main__":
    sys.exit(main())
