# -*- coding: utf-8 -*-
"""Évaluation d'un adaptateur à travers le vrai pipeline RAG (`answer_one`).

Le serveur llama.cpp doit tourner (start-llm.bat) avec l'adaptateur à mesurer ;
`--tag` ne fait que nommer la mesure. Les garde-fous masquent une partie des
défauts : on note donc la sortie brute du modèle (avant tout contrôle) en plus
de la réponse finale et des interventions du pipeline.

    python -m sowhen.evaluate run --file data/sft/eval_questions.jsonl --tag v5
    python -m sowhen.evaluate run --file … --tag v5 --ja-arm both
    python -m sowhen.evaluate run --file … --tag base --no-lora
    python -m sowhen.evaluate compare v5 v6

Format d'entrée (une ligne par cas) : {"id", "question", "history"?, "lang"?,
"kind"?, "expected_sources"?, "reference"?}. L'ancien `sowhen_eval.jsonl`
(id/category/question/expected/expected_sources) et les lignes rendues de
`eval.jsonl` (champ "meta") sont aussi acceptés.

Sorties : runs/eval_<tag>.jsonl (un cas par ligne), runs/eval_<tag>.summary.json,
et pour `compare` : runs/compare_<tags>.md (tableau + réponses côte à côte).
"""

import argparse
import contextlib
import difflib
import io
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from . import config

RUNS_DIR = config.ROOT / "runs"

# Ligne « Sources : » ou identifiant d'extrait recopié dans la sortie brute.
_LEAK = re.compile(r"(?im)(^|[.!?]\s+)\W*(sources?|r[ée]f[ée]rences?)\s*:|\b(qa|tech)_\d+")
_BULLET = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+")
# Le studio parle à la 1re personne (« Je réalise… », « Nous avons conçu… »).
_FIRST_PERSON = {
    "fr": re.compile(
        r"\b(je|j) (realise|concois|developpe|propose|cree|produis|accompagne"
        r"|ai (realise|concu|developpe|travaille|cree|produit))\b"
        r"|\bnous (avons|realisons|proposons|sommes|travaillons|concevons|developpons"
        r"|accompagnons|creons)\b|\bnotre (studio|equipe|expertise|savoir)\b"
        r"|\bnos (projets|clients|equipes|realisations|experiences)\b"),
    "en": re.compile(r"(?i)\b(we|our|ours|us)\b|\bI (create|design|develop|made|built|produce)\b"),
    "ja": re.compile(r"私たち|弊社|当社|我々"),
}
_VOUS = re.compile(r"(?<!rendez-)(?<!rendez )\b(vous|votre|vos)\b")
_SENT_SPLIT = re.compile(r"(?<=[.!?。！？])\s*")
COPY_LIMIT = 60


def _load(path):
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        meta = row.get("meta", row)
        question = meta.get("question")
        if not question:
            raise SystemExit(f"{path}:{n} : pas de champ « question »")
        items.append({
            "id": meta.get("id") or meta.get("example_id") or f"L{n}",
            "question": question,
            "history": meta.get("history") or [],
            "lang": meta.get("lang"),
            "kind": meta.get("kind") or meta.get("category") or "",
            "expected_sources": meta.get("expected_sources") or [],
            "reference": meta.get("reference") or meta.get("expected") or meta.get("answer"),
        })
    return items


def _sentences(text):
    return [s for s in _SENT_SPLIT.split(text.strip()) if len(s.strip()) > 1]


def _answer_part(text):
    return text.split("Réponse / extrait :", 1)[-1]


def _longest_copy(answer, sources):
    best = 0
    for src in sources:
        m = difflib.SequenceMatcher(None, answer, src, autojunk=False)
        best = max(best, m.find_longest_match(0, len(answer), 0, len(src)).size)
    return best


def _language_ok(c, text, lang):
    if not text.strip():
        return False
    if lang == "ja":
        return c.is_japanese(text)
    return c._language(text) == lang


def score(c, item, trace, final, docs_by_id, docs):
    """Mesures sur la sortie brute (`generated` = après _strip_meta, `raw` = avant)."""
    lang = trace.get("lang") or "fr"
    route = trace.get("route") or ""
    raw = trace.get("raw") or ""
    gen = trace.get("generated") or ""
    hits = [docs_by_id[h["id"]] for h in trace.get("hits", []) if h["id"] in docs_by_id]
    previous = [m["content"] for m in item["history"] if m.get("role") == "assistant"]
    m = {"route": route, "lang": lang, "generated_model": bool(gen)}
    if not gen:
        # Message fixe : le modèle n'a pas été appelé.
        m.update(lang_ok=_language_ok(c, final, lang))
        return m
    facts = " ".join(h["text"] for h in hits) + " " + config.system_prompt()
    norm = c._normalize(gen)
    from .textcheck import unverified_numbers
    said = " ".join(previous)
    with contextlib.redirect_stdout(io.StringIO()):
        names_checked, _ = c._guard_names(gen, facts + " " + said, docs, trace.get("q_work") or
                                          item["question"], lang, trace.get("register"),
                                          smalltalk=route == "smalltalk")
    sents = _sentences(gen)
    before = c._previous_sentences(previous) if previous else []
    m.update(
        leak=bool(_LEAK.search(raw)),
        figures=bool(unverified_numbers(gen, facts)),
        names=names_checked != gen,
        first_person=bool(_FIRST_PERSON.get(lang, _FIRST_PERSON["fr"]).search(
            norm if lang == "fr" else gen)),
        bullets=bool(_BULLET.search(gen)),
        sentences=len(sents),
        words=len(gen.split()),
        chars=len(gen),
        copy_max=_longest_copy(gen, [_answer_part(h["text"]) for h in hits]) if hits else 0,
        lang_ok_raw=_language_ok(c, gen, lang),
        lang_ok=_language_ok(c, final, lang),
    )
    m["copy"] = m["copy_max"] > COPY_LIMIT
    if lang == "fr" and trace.get("register"):
        if trace["register"] == "vous":
            m["register_error"] = bool(c._TU_FORMS.search(norm))
        else:
            m["register_error"] = bool(_VOUS.search(norm))
    if route == "sector":
        m["sector_denial"] = bool(c._SECTOR_DENIAL.search(norm))
    if previous:
        m["repeat"] = bool(c._repeats(gen, previous)
                           or any(c._said_before(s, before) for s in sents))
    if item["expected_sources"] and trace.get("hits"):
        ids = {h["id"] for h in trace["hits"]}
        m["retrieval_hit"] = any(s in ids for s in item["expected_sources"])
    return m


def pipeline_flags(trace, final):
    checked = trace.get("checked")
    gen = trace.get("generated")
    return {
        "fixed_message": (trace.get("route") or "").startswith("fixed:") or bool(trace.get("fixed")),
        "guard_figures": bool(trace.get("guard_figures")),
        "guard_names": bool(trace.get("guard_names")),
        "role_unconfirmed": bool(trace.get("role_unconfirmed")),
        "regenerated": bool(trace.get("regenerated")),
        "dropped_repeats": bool(trace.get("dropped_repeats")),
        "sector_fallback": bool(trace.get("sector_fallback")),
        "exact_fallback": bool(trace.get("exact_fallback")),
        "vocab_fixed": bool(trace.get("vocab_fixed")),
        "question_fixed": bool(trace.get("question_fixed")),
        "question_corrected": bool(trace.get("question_corrected")),
        "changed_by_pipeline": bool(gen) and checked is not None and checked != gen,
    }


def cmd_run(a):
    from . import chat_gguf as c
    from .rag import get_embedder, load_rag

    if not c.healthy():
        raise SystemExit(f"serveur llama.cpp injoignable sur le port {config.GGUF_PORT} "
                         "(lancer start-llm.bat avec l'adaptateur à mesurer)")
    items = _load(a.file)
    if a.lang:
        items = [i for i in items if (i["lang"] or c._language(i["question"])) in a.lang]
    if a.limit:
        items = items[:a.limit]
    emb, docs = load_rag()
    embedder = get_embedder()
    docs_by_id = {d["id"]: d for d in docs}
    args = SimpleNamespace(top_k=7, max_tokens=350, temperature=0.0,
                           min_score=config.MIN_RETRIEVAL_SCORE,
                           soft_min_score=c.SOFT_MIN_SCORE)
    calls = defaultdict(int)
    real_post, real_chat = c.post, c.chat_completion

    def counting_post(port, path, payload, timeout=600):
        calls[path] += 1
        return real_post(port, path, payload, timeout)

    def counting_chat(payload, port=config.GGUF_PORT, timeout=600):
        # Génération (LangChain ou HTTP) : comptée comme avant, sous son chemin.
        calls["/v1/chat/completions"] += 1
        return real_chat(payload, port, timeout)

    c.post, c.chat_completion = counting_post, counting_chat
    if a.no_lora and not c._set_lora_scale(0.0):
        raise SystemExit("--no-lora : impossible de couper l'adaptateur (serveur sans --lora ?)")
    RUNS_DIR.mkdir(exist_ok=True)
    out_path = RUNS_DIR / f"eval_{a.tag}.jsonl"
    rows, done = [], set()
    if a.resume and out_path.exists():
        rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines()
                if l.strip()]
        done = {(r["id"], r["arm"]) for r in rows}
        print(f"reprise : {len(done)} cas déjà mesurés dans {out_path.name}")
    try:
        with out_path.open("a" if a.resume else "w", encoding="utf-8") as out:
            for n, item in enumerate(items, 1):
                lang = item["lang"] or c._language(item["question"])
                arms = ([False, True] if a.ja_arm == "both" else [a.ja_arm == "direct"]) \
                    if lang == "ja" else [config.JA_DIRECT]
                for direct in arms:
                    arm = ("ja_direct" if direct else "ja_translate") if lang == "ja" else ""
                    if (item["id"], arm) in done:
                        continue
                    config.JA_DIRECT = direct
                    calls.clear()
                    trace = {}
                    t = time.time()
                    with contextlib.redirect_stdout(io.StringIO()) as log:
                        result = c.answer_one(item["question"], embedder, emb, docs, args,
                                              history=item["history"], collect=True,
                                              trace=trace)
                    final = result["answer"]
                    row = {
                        "id": item["id"], "tag": a.tag, "kind": item["kind"],
                        "arm": arm,
                        "question": item["question"], "history": item["history"],
                        "reference": item["reference"], "final": final,
                        "seconds": round(time.time() - t, 1),
                        "llm_calls": calls.get("/v1/chat/completions", 0),
                        "trace": trace,
                        "metrics": score(c, item, trace, final, docs_by_id, docs),
                        "pipeline": pipeline_flags(trace, final),
                        "log": log.getvalue()[-2000:],
                    }
                    rows.append(row)
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    print(f"[{n}/{len(items)}] {item['id']} {row['arm']} "
                          f"route={trace.get('route')} {row['seconds']}s", flush=True)
    finally:
        c.post, c.chat_completion = real_post, real_chat
        if a.no_lora:
            c._set_lora_scale(1.0)
    summary = summarize(rows)
    (RUNS_DIR / f"eval_{a.tag}.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(render_table({a.tag: summary}))


BOOL_METRICS = ["leak", "figures", "names", "first_person", "register_error",
                "sector_denial", "repeat", "bullets", "copy", "lang_ok_raw", "lang_ok",
                "retrieval_hit"]
PIPE_METRICS = ["fixed_message", "changed_by_pipeline", "guard_figures", "guard_names",
                "role_unconfirmed", "regenerated", "dropped_repeats", "sector_fallback",
                "exact_fallback", "vocab_fixed", "question_fixed",
                "question_corrected"]


def _group_key(row):
    lang = row["metrics"].get("lang", "fr")
    return lang + (f"/{row['arm'].split('_', 1)[1]}" if row["arm"] else "")


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[_group_key(r)].append(r)
    out = {}
    for name, rs in groups.items():
        s = {"n": len(rs), "model_answers": sum(r["metrics"].get("generated_model", False)
                                                for r in rs)}
        for k in BOOL_METRICS:
            vals = [r["metrics"][k] for r in rs if k in r["metrics"]]
            if vals:
                s[k] = {"rate": round(sum(vals) / len(vals), 3), "n": len(vals)}
        for k in PIPE_METRICS:
            # .get : les runs antérieurs n'ont pas les drapeaux ajoutés depuis.
            s[k] = {"rate": round(sum(r["pipeline"].get(k, False) for r in rs) / len(rs), 3),
                    "n": len(rs)}
        for k in ("sentences", "words", "copy_max"):
            vals = [r["metrics"][k] for r in rs if k in r["metrics"]]
            if vals:
                s[k + "_mean"] = round(sum(vals) / len(vals), 1)
        s["seconds_mean"] = round(sum(r["seconds"] for r in rs) / len(rs), 1)
        out[name] = s
    return out


_LABELS = {
    "leak": "Fuite « Sources » (brut)", "figures": "Chiffre non vérifié (brut)",
    "names": "Nom inconnu (brut)", "first_person": "« je/nous » du studio (brut)",
    "register_error": "Erreur tu/vous (brut)", "sector_denial": "Déni de secteur (brut)",
    "repeat": "Répétition de l'historique (brut)", "bullets": "Puces (brut)",
    "copy": f"Copie > {COPY_LIMIT} car. (brut)", "lang_ok_raw": "Bonne langue (brut)",
    "lang_ok": "Bonne langue (final)", "retrieval_hit": "Fiche attendue retrouvée",
    "fixed_message": "Message fixe", "changed_by_pipeline": "Réponse retouchée",
    "guard_figures": "Garde-fou chiffres", "guard_names": "Garde-fou noms",
    "role_unconfirmed": "Rôle non confirmé", "regenerated": "Régénération",
    "dropped_repeats": "Phrases répétées retirées", "sector_fallback": "Repli secteur",
    "exact_fallback": "Repli fiche exacte",
    "vocab_fixed": "Orthographe de la réponse corrigée",
    "question_fixed": "Orthographe de la question corrigée",
    "question_corrected": "Question corrigée par le modèle",
    "sentences_mean": "Phrases (moyenne)", "words_mean": "Mots (moyenne)",
    "copy_max_mean": "Plus longue copie (car.)", "seconds_mean": "Secondes (moyenne)",
}


def render_table(summaries, group="all"):
    tags = list(summaries)
    lines = [f"### Groupe : {group}", "",
             "| Mesure | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    n = " | ".join(str(summaries[t].get(group, {}).get("n", "-")) for t in tags)
    lines.append(f"| Cas | {n} |")
    for k, label in _LABELS.items():
        cells = []
        for t in tags:
            v = summaries[t].get(group, {}).get(k)
            if v is None:
                cells.append("-")
            elif isinstance(v, dict):
                cells.append(f"{100 * v['rate']:.0f} % ({v['n']})")
            else:
                cells.append(str(v))
        if any(x != "-" for x in cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def cmd_compare(a):
    summaries, rows = {}, {}
    for tag in a.tags:
        path = RUNS_DIR / f"eval_{tag}.jsonl"
        rs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows[tag] = {(r["id"], r["arm"]): r for r in rs}
        summaries[tag] = summarize(rs)
    groups = sorted({g for s in summaries.values() for g in s}, key=lambda g: (g != "all", g))
    parts = ["# Comparaison : " + ", ".join(a.tags), ""]
    parts += [render_table(summaries, g) for g in groups]
    parts += ["## Réponses côte à côte", ""]
    keys = list(dict.fromkeys(k for t in a.tags for k in rows[t]))
    for key in keys:
        first = next(rows[t][key] for t in a.tags if key in rows[t])
        parts.append(f"### {key[0]} {key[1]} — {first['kind']}")
        for m in first["history"]:
            parts.append(f"> ({m['role']}) {m['content'][:300]}")
        parts.append(f"> **{first['question']}**\n")
        if first.get("reference"):
            parts.append(f"- *référence* : {first['reference']}")
        for t in a.tags:
            r = rows[t].get(key)
            if not r:
                continue
            flags = [k for k in ("leak", "figures", "names", "first_person", "register_error",
                                 "repeat", "copy") if r["metrics"].get(k)]
            raw = r["trace"].get("generated") or ""
            parts.append(f"- **{t}** [{r['trace'].get('route')}] {r['final']}"
                         + (f"  \n  brut : {raw}" if raw and raw != r["final"] else "")
                         + (f"  \n  ⚠ {', '.join(flags)}" if flags else ""))
        parts.append("")
    out = RUNS_DIR / f"compare_{'_'.join(a.tags)}.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print("\n".join(render_table(summaries, g) for g in groups))
    print("→", out)


def build_parser(sub=None):
    p = sub.add_parser("evaluate", help="évaluation à travers le pipeline RAG") if sub \
        else argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = p.add_subparsers(dest="action", required=True)
    r = s.add_parser("run", help="mesurer l'adaptateur servi sur le port 8091")
    r.add_argument("--file", required=True, help="JSONL de questions (voir le docstring)")
    r.add_argument("--tag", required=True, help="nom de la mesure (v5, v6, base…)")
    r.add_argument("--ja-arm", choices=["translate", "direct", "both"], default="translate",
                   help="japonais : réponse traduite (défaut actuel), directe, ou les deux")
    r.add_argument("--no-lora", action="store_true", help="adaptateur coupé (modèle de base)")
    r.add_argument("--lang", nargs="+", choices=["fr", "en", "ja"], help="filtrer par langue")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--resume", action="store_true",
                   help="reprendre une mesure interrompue (garde les cas déjà notés)")
    r.set_defaults(func=cmd_run)
    c = s.add_parser("compare", help="tableau comparatif de mesures déjà faites")
    c.add_argument("tags", nargs="+")
    c.set_defaults(func=cmd_compare)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
