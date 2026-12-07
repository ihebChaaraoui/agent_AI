# -*- coding: utf-8 -*-
"""Graines du jeu v6 : questions (et conversations) à faire passer dans le pipeline.

    python -m sowhen.sft.seeds pool       # anciens fichiers -> data/sft/pool.jsonl
    python -m sowhen.sft.seeds assemble   # data/sft/questions/*.jsonl -> data/sft/seeds.jsonl

`pool` fusionne et dédoublonne les quatre anciens jeux (copiés dans data/raw/,
non versionné) : chaque question est rattachée à sa fiche de documents.json
quand elle en reprend la question. Les anciennes réponses ne servent que
d'indice (champ `hint`) ; les consignes de rédaction (« écris un article… »)
sont écartées.

`assemble` réunit les graines rédigées (anciennes questions retenues, questions
nouvelles, versions anglaises et japonaises) en un seul fichier et vérifie
leur forme. Une graine :

    {"seed_id", "conv_id", "turns": [{"q", "fr"?}], "kind", "lang",
     "register", "family", "origin", "hint", "parent"?}

- `turns` : tours utilisateur successifs (une conversation = plusieurs tours) ;
  `fr` est la traduction française d'un tour japonais (sert à la recherche) ;
- `family` : groupe de découpage train/éval (fiche principale ou thème) ; les
  versions EN/JA gardent la famille de la graine française (`parent`).
"""

import argparse
import json
import re
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .. import config

DATA = config.ROOT / "data"
RAW = DATA / "raw"
SFT = DATA / "sft"

RAW_SOURCES = {
    "alpaca_train.jsonl": Path.home() / "Desktop" / "Nouveau dossier (2)" / "alpaca_train.jsonl",
    "sowhen_sft.jsonl": Path.home() / "Desktop" / "unsloth" / "sowhen_sft.jsonl",
    "sowhen_refusal_pairs.jsonl": Path.home() / "Desktop" / "sowhen_refusal_pairs.jsonl",
    "sowhen_sft_extra.jsonl": config.ROOT / "sowhen_sft_extra.jsonl",
    "sowhen_eval.jsonl": Path.home() / "Desktop" / "sowhen_eval.jsonl",
}

KINDS = ["grounded", "history", "exact", "cautious", "absent", "sector", "entity",
         "conversation"]
LANGS = ["fr", "en", "ja"]

# Consignes de rédaction des anciens jeux : hors usage de l'assistant.
_WRITING = re.compile(
    r"^(write|ecris|redige|draft|compose|genere|imagine|propose un|cree un)\b"
    r"|\b(article|blog|post linkedin|newsletter|communique)\b"
    r"|\bin (two|three|\d) sentences\b|\ben (deux|trois|\d) phrases\b")


def norm(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9?぀-ヿ一-鿿 ]+", " ", text)).strip()


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()
            if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def import_raw():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, src in RAW_SOURCES.items():
        dst = RAW / name
        if not dst.exists():
            if not src.exists():
                sys.exit(f"ancien fichier introuvable : {src} (le copier dans {dst})")
            shutil.copyfile(src, dst)


def _language(text):
    from ..chat_gguf import _language as lang
    return lang(text)


def cmd_pool(a):
    import_raw()
    docs = json.loads((config.RAG_DIR / "documents.json").read_text(encoding="utf-8"))
    by_question = {}
    for d in docs:
        by_question.setdefault(norm(d["question"]), d["id"])
    eval_ids = {norm(r["question"]) for r in read_jsonl(RAW / "sowhen_eval.jsonl")}

    entries, skipped = {}, Counter()

    def add(question, answer, origin, type_=None, turns=None):
        question = question.strip()
        key = norm(" || ".join(turns) if turns else question)
        if not key:
            return
        if _WRITING.search(norm(question)) or any(_WRITING.search(norm(t)) for t in turns or []):
            skipped["consigne de rédaction"] += 1
            return
        if key in eval_ids:
            skipped["question de l'ancienne évaluation"] += 1
            return
        if key in entries:
            entries[key]["origins"].append(origin)
            skipped["doublon"] += 1
            return
        entries[key] = {
            "question": question, "turns": turns, "lang": _language(turns[0] if turns else question),
            "gold": by_question.get(norm(question)) if not turns else None,
            "type": type_, "hint": (answer or "").strip()[:600], "origins": [origin],
        }

    for r in read_jsonl(RAW / "alpaca_train.jsonl"):
        add(r["instruction"], r["output"], "alpaca")
    for r in read_jsonl(RAW / "sowhen_sft.jsonl"):
        msgs = [m for m in r["messages"] if m["role"] != "system"]
        users = [m["content"] for m in msgs if m["role"] == "user"]
        answers = [m["content"] for m in msgs if m["role"] == "assistant"]
        if len(users) > 1:
            add(users[0], answers[0] if answers else "", "sft_multi", turns=users)
        elif users:
            add(users[0], answers[0] if answers else "", "sft")
    for r in read_jsonl(RAW / "sowhen_refusal_pairs.jsonl"):
        add(r["instruction"], r["output"], "refusal", r.get("_type"))
    for r in read_jsonl(RAW / "sowhen_sft_extra.jsonl"):
        add(r["instruction"], r["output"], "extra", r.get("_type"))

    rows = []
    for n, e in enumerate(entries.values()):
        rows.append({"pool_id": f"P{n:04d}", **e})
    write_jsonl(SFT / "pool.jsonl", rows)
    langs = Counter(r["lang"] for r in rows)
    print(f"{len(rows)} entrées -> {SFT / 'pool.jsonl'}")
    print("langues :", dict(langs))
    print("rattachées à une fiche :", sum(1 for r in rows if r["gold"]))
    print("conversations :", sum(1 for r in rows if r["turns"]))
    print("types :", dict(Counter(r["type"] for r in rows if r["type"])))
    print("écartées :", dict(skipped))


PLAN_QUOTAS = {"exact": 90, "grounded": 180, "paraphrase": 400}


def cmd_plan(a):
    """Anciennes questions retenues telles quelles (questions/old.jsonl) et fiches à
    paraphraser (qwork/para_NN.jsonl), d'après la route que le pipeline leur donne."""
    import random
    from .pipeline import Pipeline

    rnd = random.Random(a.seed)
    pool = read_jsonl(SFT / "pool.jsonl")
    pilot = set()
    for path in (SFT / "questions").glob("*.jsonl"):
        if path.name != "old.jsonl":
            pilot |= {norm(t["q"]) for s in read_jsonl(path) for t in s["turns"]}
    pipe = Pipeline()
    routes = {}
    for p in pool:
        if not p["turns"] and norm(p["question"]) not in pilot:
            cap = pipe.capture(p["question"])
            ids = [h["id"] for h in (cap["call"] or {}).get("hits", [])]
            routes[p["pool_id"]] = (cap["route"], ids)
    rnd.shuffle(pool)

    def seed(p, kind, sid, lang=None):
        fam = p["gold"] or f"q_{_hash6(p['question'])}"
        return {"seed_id": sid, "conv_id": sid, "turns": [{"q": p["question"]}], "kind": kind,
                "lang": lang or p["lang"], "register": None, "family": fam,
                "origin": "old", "hint": p["hint"]}

    out, used_gold = [], set()
    by_route = defaultdict(list)
    for p in pool:
        if p["pool_id"] in routes:
            by_route[(p["lang"], routes[p["pool_id"]][0])].append(p)
    for p in by_route[("fr", "exact")][:PLAN_QUOTAS["exact"]]:
        out.append(seed(p, "exact", f"OX{len(out):04d}"))
        used_gold.add(p["gold"])
    n = 0
    for p in by_route[("fr", "grounded")]:
        if n >= PLAN_QUOTAS["grounded"] or p["gold"] in used_gold:
            continue
        if p["gold"] and p["gold"] not in routes[p["pool_id"]][1]:
            continue        # fiche attendue absente des extraits : la question est trompeuse
        out.append(seed(p, "grounded", f"OG{n:04d}"))
        used_gold.add(p["gold"])
        n += 1
    for i, p in enumerate(by_route[("fr", "cautious")]):
        kind = "cautious"
        out.append(seed(p, kind, f"OC{i:04d}"))
    for i, p in enumerate(by_route[("en", "grounded")] + by_route[("en", "cautious")]):
        out.append(seed(p, "grounded" if routes[p["pool_id"]][0] == "grounded" else "cautious",
                        f"OE{i:04d}", lang="en"))
    for i, p in enumerate(q for q in pool if q["turns"] and q["lang"] == "fr"):
        sid = f"OM{i:04d}"
        out.append({"seed_id": sid, "conv_id": sid, "turns": [{"q": t} for t in p["turns"]],
                    "kind": "history", "lang": "fr", "register": None,
                    "family": f"mt_old_{i:03d}", "origin": "old", "hint": p["hint"]})
    write_jsonl(SFT / "questions" / "old.jsonl", out)
    print(f"{len(out)} graines reprises -> questions/old.jsonl :",
          dict(Counter((s["lang"], s["kind"]) for s in out)))

    # Fiches à paraphraser : fiches retrouvées par leur propre question, non reprises.
    docs = {d["id"]: d for d in json.loads(
        (config.RAG_DIR / "documents.json").read_text(encoding="utf-8"))}
    cands = [p for p in pool if p["lang"] == "fr" and p["gold"] and p["gold"] not in used_gold
             and p["pool_id"] in routes and p["gold"] in routes[p["pool_id"]][1]]
    seen, para = set(), []
    for p in cands:
        if p["gold"] in seen:
            continue
        seen.add(p["gold"])
        body = docs[p["gold"]]["text"].split("Réponse / extrait :", 1)[-1].strip()
        para.append({"gold": p["gold"], "question": p["question"], "answer": body[:500]})
        if len(para) >= PLAN_QUOTAS["paraphrase"]:
            break
    work = SFT / "qwork"
    work.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(para), 100):
        write_jsonl(work / f"para_{i // 100:02d}.jsonl", para[i:i + 100])
    print(f"{len(para)} fiches à paraphraser -> qwork/para_*.jsonl")


def _hash6(text):
    import hashlib
    return hashlib.sha1(norm(text).encode()).hexdigest()[:6]


def check_seed(s):
    errors = []
    for k in ("seed_id", "turns", "kind", "lang", "family", "origin"):
        if not s.get(k):
            errors.append(f"champ manquant : {k}")
    if s.get("kind") not in KINDS:
        errors.append(f"kind inconnu : {s.get('kind')}")
    if s.get("lang") not in LANGS:
        errors.append(f"lang inconnue : {s.get('lang')}")
    turns = s.get("turns") or []
    if not all(isinstance(t, dict) and t.get("q") for t in turns):
        errors.append("turns : liste de {q, fr?}")
    if s.get("lang") == "ja" and not all(t.get("fr") for t in turns):
        errors.append("tour japonais sans traduction française (fr)")
    if s.get("lang") == "ja" and not s.get("parent"):
        errors.append("version japonaise sans parent")
    if s.get("register") not in (None, "tu", "vous"):
        errors.append("register : tu, vous ou null")
    return errors


def cmd_assemble(a):
    seeds, seen, bad = [], set(), 0
    files = sorted((SFT / "questions").glob("*.jsonl"))
    if not files:
        sys.exit(f"aucun fichier dans {SFT / 'questions'}")
    for path in files:
        for n, s in enumerate(read_jsonl(path), 1):
            s.setdefault("conv_id", s.get("seed_id"))
            errors = check_seed(s)
            key = (s.get("lang"), norm(" || ".join(t.get("q", "") for t in s.get("turns", []))))
            if key in seen:
                errors.append("question en double")
            if errors:
                bad += 1
                print(f"{path.name}:{n} {s.get('seed_id')} : {'; '.join(errors)}")
                continue
            seen.add(key)
            seeds.append(s)
    ids = Counter(s["seed_id"] for s in seeds)
    dup = [i for i, k in ids.items() if k > 1]
    if dup:
        sys.exit(f"seed_id en double : {dup[:10]}")
    parents = {s["seed_id"] for s in seeds if s["lang"] == "fr"}
    for s in seeds:
        if s.get("parent") and s["parent"] not in parents:
            sys.exit(f"{s['seed_id']} : parent {s['parent']} absent")
    write_jsonl(SFT / "seeds.jsonl", seeds)
    print(f"{len(seeds)} graines -> {SFT / 'seeds.jsonl'} ({bad} rejetées)")
    for lang in LANGS:
        c = Counter(s["kind"] for s in seeds if s["lang"] == lang)
        if c:
            print(f"  {lang} :", dict(sorted(c.items())))
    if bad and not a.allow_errors:
        sys.exit(1)


XLATE_QUOTAS = {
    # Peu de conversations atteignent le modèle (la plupart reçoivent un message
    # fixe) : elles sont partagées entre les deux langues.
    "ja": {"grounded": 122, "history": 35, "exact": 25, "cautious": 30, "absent": 30,
           "sector": 20, "entity": 20, "conversation": 18},
    "en": {"grounded": 59, "history": 20, "exact": 15, "cautious": 20, "absent": 20,
           "sector": 15, "entity": 15, "conversation": 16},
}
XLATE_PREFIX = {"en": "XE", "ja": "XJ"}


def cmd_xlate(a):
    """Graines françaises à traduire : toutes leurs réponses sont acceptées."""
    accepted = {r["task_id"]: r for r in read_jsonl(SFT / "answers" / "accepted.jsonl")}
    seeds = [s for s in read_jsonl(SFT / "seeds.jsonl") if s["lang"] == "fr"]
    done = {s.get("parent") for s in read_jsonl(SFT / "seeds.jsonl") if s.get("parent")}
    ok = []
    for s in seeds:
        rows = [accepted.get(f"{s['seed_id']}#t{i}") for i in range(len(s["turns"]))]
        if all(r and r["lang"] == "fr" for r in rows) and s["seed_id"] not in done:
            ok.append((s, rows))
    used, work = set(), SFT / "qwork"
    for lang, quotas in XLATE_QUOTAS.items():
        picked = []
        for kind, n in quotas.items():
            cands = sorted((x for x in ok if x[0]["kind"] == kind and x[0]["seed_id"] not in used),
                           key=lambda x: _hash6(lang + x[0]["seed_id"]))
            picked += cands[:n]
            if len(cands) < n:
                print(f"{lang} {kind} : {len(cands)} graine(s) sur {n}")
        for i, (s, rows) in enumerate(picked):
            used.add(s["seed_id"])
        recs = [{"seed_id": f"{XLATE_PREFIX[lang]}{i:04d}", "lang": lang, "parent": s["seed_id"],
                 "kind": s["kind"], "family": s["family"], "parent_register": rows[0]["register"],
                 "turns": [{"fr": t["q"], "fr_answer": r["answer"]} for t, r in zip(s["turns"], rows)]}
                for i, (s, rows) in enumerate(picked)]
        for b in range(0, len(recs), a.batch):
            write_jsonl(work / f"xlate_{lang}_{b // a.batch:02d}.jsonl", recs[b:b + a.batch])
        print(f"{lang} : {len(recs)} graine(s) en {-(-len(recs) // a.batch)} fichier(s)",
              dict(Counter(r["kind"] for r in recs)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("pool").set_defaults(func=cmd_pool)
    pl = s.add_parser("plan")
    pl.add_argument("--seed", type=int, default=7)
    pl.set_defaults(func=cmd_plan)
    a = s.add_parser("assemble")
    a.add_argument("--allow-errors", action="store_true")
    a.set_defaults(func=cmd_assemble)
    x = s.add_parser("xlate", help="graines FR à traduire en EN/JA (data/sft/qwork/xlate_*)")
    x.add_argument("--batch", type=int, default=30)
    x.set_defaults(func=cmd_xlate)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
