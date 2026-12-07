# -*- coding: utf-8 -*-
"""Assemblage du jeu v6 : réponses acceptées -> train.jsonl / eval.jsonl.

    python -m sowhen.sft.build [--eval-share 0.11]

1. Vérifie que chaque réponse acceptée a été validée sur le corpus et les
   consignes actuels (empreinte) : sinon recapturer et revalider.
2. Découpe par groupe (`family` : fiche principale, conversation, thème) : une
   paraphrase, une relance ou une version EN/JA reste du même côté que
   l'original. Les familles des items de l'ancienne évaluation (origin
   « old_eval ») vont toujours en évaluation.
3. Rend chaque exemple avec `rag_messages` / `conversation_messages` (les
   fonctions de l'API) et le chat template du tokenizer ; vérifie le masque
   des labels (réponse + <|eot_id|>, un BOS) et la longueur (<= 3072 tokens).
4. Variante 2048 (préréglage 8 Go) : retire les extraits non cités (les plus
   longs d'abord) tant que l'exemple dépasse ; les exemples encore trop longs
   sont écartés (comptés et listés).

Sorties dans data/sft/ : examples.jsonl, train.jsonl, eval.jsonl,
train.2048.jsonl, eval.2048.jsonl, eval_questions.jsonl (pour
sowhen.evaluate), manifest.json.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict

from ..data import check_encoding, encode_example
from .capture import ACCEPTED
from .pipeline import Pipeline
from .seeds import SFT, read_jsonl, write_jsonl

TARGET = {  # composition visée (train, eval), voir docs/entrainement-v6.md
    ("fr", "grounded"): (480, 58), ("fr", "history"): (200, 24), ("fr", "exact"): (70, 9),
    ("fr", "cautious"): (130, 16), ("fr", "absent"): (110, 14), ("fr", "sector"): (60, 8),
    ("fr", "entity"): (60, 8), ("fr", "conversation"): (90, 13),
    ("en", "*"): (300, 36), ("ja", "*"): (300, 36),
}
MAX_LEN = 3072
SHORT_LEN = 2048


def _hash(text):
    return hashlib.sha1(text.encode()).hexdigest()


def target_key(lang, kind):
    return (lang, kind) if lang == "fr" else (lang, "*")


def split_families(examples, seeds, eval_share):
    """Familles -> "train" | "eval". Glouton dans l'ordre d'un hachage stable :
    une famille va en évaluation tant que ses strates (langue, type) sont sous
    leur part cible."""
    fam_examples = defaultdict(list)
    for ex in examples:
        fam_examples[ex["family"]].append(ex)
    forced = {s["family"] for s in seeds.values() if s.get("origin") == "old_eval"}
    totals = Counter(target_key(e["lang"], e["kind"]) for e in examples)
    want = {k: round(v * eval_share) for k, v in totals.items()}
    have = Counter()
    side = {}
    for fam in sorted(fam_examples, key=lambda f: (f not in forced, _hash(f))):
        keys = Counter(target_key(e["lang"], e["kind"]) for e in fam_examples[fam])
        if fam in forced or all(have[k] + n <= want[k] + 1 for k, n in keys.items()):
            side[fam] = "eval"
            have.update(keys)
        else:
            side[fam] = "train"
    return side


def shorten(pipe, tok, ex, call, limit):
    """Retire les extraits non cités, les plus longs d'abord, tant que l'exemple
    dépasse `limit` (les réponses ne citent jamais de numéro d'extrait : la
    renumérotation est sans effet sur elles)."""
    used = set(ex["used_sources"] or [])
    texts = pipe.hits_of(call)
    order = sorted((i for i in range(len(texts)) if i + 1 not in used),
                   key=lambda i: -len(texts[i]["text"]))
    removed = set()
    while True:
        hits = [h for i, h in enumerate(call["hits"]) if i not in removed]
        msgs = pipe.render({**call, "hits": hits}, ex["answer"])
        n = len(encode_example(tok, msgs)["input_ids"])
        if n <= limit or not order or len(hits) <= 1:
            return msgs, n, len(removed)
        removed.add(order.pop(0))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--eval-share", type=float, default=0.11)
    a = p.parse_args(argv)

    from transformers import AutoTokenizer
    from ..train import TOKENIZER_DIR
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    pipe = Pipeline()
    fp = pipe.fingerprint()
    seeds = {s["seed_id"]: s for s in read_jsonl(SFT / "seeds.jsonl")}
    accepted = read_jsonl(ACCEPTED)
    stale = [r["task_id"] for r in accepted if r["fingerprint"] != fp]
    if stale:
        sys.exit(f"{len(stale)} réponse(s) validée(s) sur un autre corpus ou d'autres consignes "
                 f"(ex. {stale[:5]}) : recapturer (capture tasks) et revalider.")
    examples = []
    for r in accepted:
        seed = seeds.get(r["seed_id"])
        if seed is None:
            sys.exit(f"{r['task_id']} : graine {r['seed_id']} absente de seeds.jsonl")
        family = seed["family"]
        if seed.get("parent"):
            family = seeds[seed["parent"]]["family"]
        kind = r["kind"]
        if kind == "absent" and r["answerable"] == "full":
            kind = "grounded"     # la question semblait hors corpus, les extraits y répondent
        if kind in ("grounded", "exact") and r["answerable"] == "none":
            kind = "absent"
        examples.append({**r, "kind": kind, "family": family, "origin": seed.get("origin"),
                         "example_id": r["task_id"]})
    write_jsonl(SFT / "examples.jsonl", [
        {k: e[k] for k in ("example_id", "seed_id", "turn", "family", "origin", "lang", "kind",
                           "route", "register", "question", "fr", "history", "call", "answer",
                           "used_sources", "answerable", "fingerprint")}
        for e in examples])

    side = split_families(examples, seeds, a.eval_share)
    out = {"train": [], "eval": [], "train.2048": [], "eval.2048": []}
    questions, lengths, errors, dropped_2048, shortened = [], [], [], [], 0
    for ex in examples:
        msgs = pipe.render(ex["call"], ex["answer"])
        enc = encode_example(tok, msgs)
        n = len(enc["input_ids"])
        errs = check_encoding(tok, msgs, enc)
        if n > MAX_LEN:
            errs.append(f"{n} tokens > {MAX_LEN}")
        if errs:
            errors.append((ex["example_id"], errs))
            continue
        lengths.append(n)
        part = side[ex["family"]]
        meta = {"example_id": ex["example_id"], "seed_id": ex["seed_id"],
                "family": ex["family"], "kind": ex["kind"], "lang": ex["lang"],
                "route": ex["route"], "register": ex["register"],
                "answerable": ex["answerable"], "turn": ex["turn"], "tokens": n}
        out[part].append({"messages": msgs, "meta": meta})
        short_msgs, n2, cut = (msgs, n, 0) if n <= SHORT_LEN else \
            shorten(pipe, tok, ex, ex["call"], SHORT_LEN)
        if n2 <= SHORT_LEN:
            shortened += bool(cut)
            out[part + ".2048"].append({"messages": short_msgs,
                                        "meta": {**meta, "tokens": n2, "sources_cut": cut}})
        else:
            dropped_2048.append(ex["example_id"])
        if part == "eval":
            questions.append({
                "id": ex["example_id"], "question": ex["question"], "history": ex["history"],
                "lang": ex["lang"], "kind": ex["kind"], "reference": ex["answer"],
                "expected_sources": [ex["call"]["hits"][i - 1]["id"]
                                     for i in ex["used_sources"]
                                     if 0 < i <= len(ex["call"]["hits"])],
                **({"fr": ex["fr"]} if ex.get("fr") else {}),
            })
    if errors:
        for eid, errs in errors[:20]:
            print(f"  {eid} : {'; '.join(errs)}")
        sys.exit(f"{len(errors)} exemple(s) invalide(s) : rien n'est écrit.")

    # Aucune famille à cheval.
    fam_side = defaultdict(set)
    for part in ("train", "eval"):
        for row in out[part]:
            fam_side[row["meta"]["family"]].add(part)
    crossing = [f for f, s in fam_side.items() if len(s) > 1]
    if crossing:
        sys.exit(f"familles à cheval train/éval : {crossing[:10]}")

    for name, rows in out.items():
        write_jsonl(SFT / f"{name}.jsonl", rows)
    write_jsonl(SFT / "eval_questions.jsonl", questions)

    def counts(rows):
        c = Counter(target_key(r["meta"]["lang"], r["meta"]["kind"]) for r in rows)
        return {f"{k[0]}/{k[1]}": v for k, v in sorted(c.items())}

    manifest = {
        "fingerprint": fp,
        "examples": len(examples),
        "train": counts(out["train"]), "eval": counts(out["eval"]),
        "train_total": len(out["train"]), "eval_total": len(out["eval"]),
        "families": {"train": sum(1 for s in side.values() if s == "train"),
                     "eval": sum(1 for s in side.values() if s == "eval")},
        "tokens": {"max": max(lengths), "median": sorted(lengths)[len(lengths) // 2],
                   "histogram": {f"<= {b}": sum(1 for n in lengths if n <= b)
                                 for b in (1024, 1536, 2048, 2560, 3072)}},
        "variant_2048": {"shortened": shortened, "dropped": len(dropped_2048),
                         "dropped_ids": dropped_2048},
        "register_tu_share_fr": round(
            sum(1 for e in examples if e["lang"] == "fr" and e["register"] == "tu")
            / max(1, sum(1 for e in examples if e["lang"] == "fr")), 3),
        "answerable": dict(Counter(e["answerable"] for e in examples)),
        "files": {name: _hash((SFT / f"{name}.jsonl").read_text(encoding="utf-8"))[:12]
                  for name in list(out) + ["eval_questions"]},
    }
    (SFT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"train {len(out['train'])} | eval {len(out['eval'])} | familles "
          f"{manifest['families']} | tokens max {manifest['tokens']['max']}")
    print(f"{'strate':16} {'train':>6} {'cible':>6} {'eval':>6} {'cible':>6}")
    tr, ev = manifest["train"], manifest["eval"]
    for (lang, kind), (t_want, e_want) in TARGET.items():
        k = f"{lang}/{kind}"
        print(f"{k:16} {tr.get(k, 0):6d} {t_want:6d} {ev.get(k, 0):6d} {e_want:6d}")
    print("histogramme :", manifest["tokens"]["histogram"])
    print("variante 2048 :", {k: v for k, v in manifest["variant_2048"].items()
                              if k != "dropped_ids"})


if __name__ == "__main__":
    main()
