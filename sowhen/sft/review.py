"""Seconde lecture des réponses acceptées.

  python -m sowhen.sft.review prepare   # lots data/sft/review/review_NN.jsonl
  python -m sowhen.sft.review apply     # *.out.jsonl -> data/sft/answers/review_fixes.jsonl

Sont relues : toutes les réponses qui iront en évaluation, toutes les réponses
japonaises et 20 % des autres (tirage stable par hachage). Les relecteurs
suivent data/sft/REVIEW_BRIEF.md et écrivent `review_NN.out.jsonl` (une ligne
par réponse signalée, avec une correction). `apply` en fait un fichier de
réponses ordinaire, à repasser dans `python -m sowhen.sft.validate`.
"""
import argparse
import hashlib
from collections import Counter

from .build import split_families
from .seeds import SFT, read_jsonl, write_jsonl
from .validate import load_tasks

REVIEW = SFT / "review"
FIXES = SFT / "answers" / "review_fixes.jsonl"
SAMPLE_SHARE = 0.20
EVAL_SHARE = 0.11      # valeur par défaut de build.py --eval-share


def _draw(task_id):
    return int(hashlib.sha1(("review" + task_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def cmd_prepare(a):
    """À lancer après `python -m sowhen.sft.build` : reprend ses exemples et son découpage."""
    seeds = {s["seed_id"]: s for s in read_jsonl(SFT / "seeds.jsonl")}
    tasks = load_tasks()
    examples = [{**e, "task_id": e["example_id"]} for e in read_jsonl(SFT / "examples.jsonl")]
    side = split_families(examples, seeds, EVAL_SHARE)
    picked, why = [], Counter()
    for ex in sorted(examples, key=lambda e: e["task_id"]):
        reason = ("eval" if side[ex["family"]] == "eval" else
                  "ja" if ex["lang"] == "ja" else
                  "sample" if _draw(ex["task_id"]) < SAMPLE_SHARE else None)
        if not reason:
            continue
        why[reason] += 1
        t = tasks[ex["task_id"]]
        picked.append({
            "task_id": ex["task_id"], "lang": ex["lang"], "register": ex["register"],
            "route": ex["route"], "question": ex["question"], "history": ex["history"],
            "sources": t["sources"], "answer": ex["answer"],
            "used_sources": ex["used_sources"], "answerable": ex["answerable"],
        })
    REVIEW.mkdir(parents=True, exist_ok=True)
    for old in REVIEW.glob("review_*.jsonl"):
        if not old.name.endswith(".out.jsonl"):
            old.unlink()
    for i in range(0, len(picked), a.batch):
        write_jsonl(REVIEW / f"review_{i // a.batch:02d}.jsonl", picked[i:i + a.batch])
    print(f"{len(picked)} réponse(s) à relire en {-(-len(picked) // a.batch)} lot(s) :", dict(why))


def cmd_apply(a):
    """Sans argument : tous les lots -> review_fixes.jsonl. Avec des lots (`review_18`) :
    seulement ceux-là -> review_fixes_<lot>.jsonl, sans toucher aux corrections déjà
    retouchées à la main. Toujours valider en --dry-run d'abord : une correction
    rejetée retire aussi l'ancienne réponse de accepted.jsonl."""
    accepted = {r["task_id"]: r for r in read_jsonl(SFT / "answers" / "accepted.jsonl")}
    fixes, issues = [], Counter()
    paths = ([REVIEW / f"{lot}.out.jsonl" for lot in a.lots] if a.lots
             else sorted(REVIEW.glob("review_*.out.jsonl")))
    out = FIXES.with_name(f"review_fixes_{a.lots[0]}.jsonl") if a.lots else FIXES
    for path in paths:
        for r in read_jsonl(path):
            old = accepted.get(r.get("task_id"))
            if not old or not (r.get("fix") or "").strip():
                continue
            issues[r.get("issue", "?")] += 1
            fixes.append({
                "task_id": r["task_id"], "answer": r["fix"].strip(),
                "used_sources": r.get("used_sources") or old["used_sources"],
                "answerable": r.get("answerable") or old["answerable"],
            })
    write_jsonl(out, fixes)
    print(f"{len(fixes)} correction(s) -> {out}", dict(issues))
    print("Ensuite : python -m sowhen.sft.validate --dry-run", out, "(puis sans --dry-run)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = p.add_subparsers(dest="cmd", required=True)
    pr = s.add_parser("prepare")
    pr.add_argument("--batch", type=int, default=40)
    pr.set_defaults(func=cmd_prepare)
    ap = s.add_parser("apply")
    ap.add_argument("lots", nargs="*", help="lots à reprendre (ex. review_18) ; défaut : tous")
    ap.set_defaults(func=cmd_apply)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
