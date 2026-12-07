# -*- coding: utf-8 -*-
"""Tâches de rédaction : le prompt exact que le pipeline enverrait au modèle.

    python -m sowhen.sft.capture tasks --round 0 [--only S0001 S0002] [--batch 25]

Pour chaque graine dont le tour `round` n'a pas encore de réponse acceptée,
`answer_one` est exécuté sans modèle (pipeline.capture) avec, en historique,
les réponses acceptées des tours précédents. Une route fixe (hors périmètre,
rôle, personne inconnue) n'appelle pas le modèle : le tour est noté dans
data/sft/fixed.jsonl et la conversation s'arrête là.

Les tâches sont écrites par lots dans data/sft/tasks/batch_<round>_<NNN>.jsonl
(non versionné), au format lu par les rédacteurs (voir data/sft/STYLE_GUIDE.md) :

    {"task_id", "seed_id", "turn", "lang", "register", "kind", "route",
     "question", "question_model", "history", "sources": [{"n", "id", "text"}],
     "flags", "hint", "call"}

`call` est le prompt sous forme compacte (ids et similarités des extraits),
rendu à l'identique par pipeline.render à l'assemblage.
"""

import argparse
import json
import sys

from .pipeline import Pipeline
from .seeds import SFT, read_jsonl, write_jsonl

TASKS = SFT / "tasks"
ACCEPTED = SFT / "answers" / "accepted.jsonl"
FIXED = SFT / "fixed.jsonl"


def task_id(seed_id, turn):
    return f"{seed_id}#t{turn}"


def load_accepted():
    if not ACCEPTED.exists():
        return {}
    return {r["task_id"]: r for r in read_jsonl(ACCEPTED)}


def history_for(seed, turn, accepted):
    """Historique du tour `turn` : questions de la graine et réponses acceptées."""
    history = []
    for t in range(turn):
        prev = accepted.get(task_id(seed["seed_id"], t))
        if prev is None:
            return None
        history += [{"role": "user", "content": seed["turns"][t]["q"]},
                    {"role": "assistant", "content": prev["answer"]}]
    return history


def make_task(pipe, seed, turn, history):
    t = seed["turns"][turn]
    cap = pipe.capture(t["q"], history, fr=t.get("fr"))
    call = cap["call"]
    if call is None:
        return None, {"task_id": task_id(seed["seed_id"], turn), "route": cap["route"],
                      "question": t["q"], "final": cap["final"]}
    hits = pipe.hits_of(call)
    tr = cap["trace"]
    flags = {k: v for k, v in (("cautious", call.get("cautious")),
                               ("entity", call.get("entity")),
                               ("sector", tr.get("sector") or None),
                               ("exact", tr.get("exact"))) if v}
    task = {
        "task_id": task_id(seed["seed_id"], turn), "seed_id": seed["seed_id"], "turn": turn,
        "lang": call.get("lang") or seed["lang"], "register": call.get("register"),
        "kind": seed["kind"],
        "route": cap["route"], "question": t["q"], "fr": t.get("fr"),
        "question_model": call["question"] if call["question"] != t["q"] else None,
        "history": history,
        "sources": [{"n": i + 1, "id": h["id"], "text": h["text"]} for i, h in enumerate(hits)],
        "flags": flags, "hint": t.get("hint") or seed.get("hint"),
        "call": call,
    }
    return task, None


def cmd_tasks(a):
    seeds = read_jsonl(SFT / "seeds.jsonl")
    if a.only:
        wanted = set(a.only)
        seeds = [s for s in seeds if s["seed_id"] in wanted]
    if a.lang:
        seeds = [s for s in seeds if s["lang"] in a.lang]
    accepted = load_accepted()
    fixed = {r["task_id"]: r for r in read_jsonl(FIXED)} if FIXED.exists() else {}
    pending_ids = set()
    if a.skip_pending:
        for path in TASKS.glob("batch_*.jsonl"):
            pending_ids |= {r["task_id"] for r in read_jsonl(path)}
    if a.retake:
        # Tâches à recapturer après un changement du pipeline : leur ancienne réponse
        # doit déjà être retirée de accepted.jsonl. Le nouveau lot, trié après
        # l'ancien, prend le dessus dans validate.load_tasks.
        retake = {line.strip() for line in open(a.retake, encoding="utf-8") if line.strip()}
        stale = {t for t in retake & set(accepted) if t.endswith(f"#t{a.round}")}
        if stale:
            raise SystemExit(f"{len(stale)} tâche(s) à recapturer encore dans accepted.jsonl : "
                             + ", ".join(sorted(stale)[:5]))
        pending_ids -= retake
        seeds = [s for s in seeds if task_id(s["seed_id"], a.round) in retake]
    pipe = Pipeline()
    tasks, new_fixed, waiting = [], [], 0
    for seed in seeds:
        if a.round >= len(seed["turns"]):
            continue
        tid = task_id(seed["seed_id"], a.round)
        if tid in accepted or tid in pending_ids:
            continue
        if any(task_id(seed["seed_id"], t) in fixed for t in range(a.round + 1)):
            continue
        history = history_for(seed, a.round, accepted)
        if history is None:
            waiting += 1
            continue
        task, fix = make_task(pipe, seed, a.round, history)
        if fix:
            new_fixed.append(fix)
        else:
            tasks.append(task)
    if new_fixed:
        write_jsonl(FIXED, list(fixed.values()) + new_fixed)
    TASKS.mkdir(parents=True, exist_ok=True)
    existing = sorted(TASKS.glob(f"batch_{a.round}_*.jsonl"))
    start = len(existing)
    for i in range(0, len(tasks), a.batch):
        path = TASKS / f"batch_{a.round}_{start + i // a.batch:03d}.jsonl"
        write_jsonl(path, tasks[i:i + a.batch])
        print(path.name, len(tasks[i:i + a.batch]))
    print(f"{len(tasks)} tâche(s), {len(new_fixed)} réponse(s) fixe(s) écartée(s), "
          f"{waiting} en attente du tour précédent")
    routes = {}
    for t in tasks:
        routes[t["route"]] = routes.get(t["route"], 0) + 1
    print("routes :", routes)
    for f in new_fixed:
        print("  fixe :", f["route"], f["question"][:90])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = p.add_subparsers(dest="cmd", required=True)
    t = s.add_parser("tasks")
    t.add_argument("--round", type=int, default=0, help="index du tour (0 = premier)")
    t.add_argument("--only", nargs="+", help="seed_id à traiter")
    t.add_argument("--lang", nargs="+", choices=["fr", "en", "ja"])
    t.add_argument("--batch", type=int, default=25)
    t.add_argument("--skip-pending", action="store_true", default=True,
                   help="ne pas recréer une tâche déjà présente dans un lot")
    t.add_argument("--retake", help="fichier de task_id à recapturer (une par ligne)")
    t.set_defaults(func=cmd_tasks)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
