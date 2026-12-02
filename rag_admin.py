# -*- coding: utf-8 -*-
"""Gestion manuelle du RAG SoWhen? (documents.json + embeddings.npz).

Commandes :
    list   [--grep REGEX] [--limit N] [--full]
    add    --id ID --question "…" (--content "…" | --content-file F)
    edit   --id ID [--question "…"] (--content "…" | --content-file F)
    check  [--query "question"] [--top-k N]

Exemples :
    python rag_admin.py list --grep tech_
    python rag_admin.py add --id techno_x_note --question "C'est quoi X ?" --content "…"
    python rag_admin.py edit --id tech_ia_note --content-file fiche_ia.txt
    python rag_admin.py check --query "C'est quoi l'IoT ?"

Règles : documents.json et embeddings.npz restent alignés (même ordre, même
nombre de lignes). Ce script n'ajoute qu'en fin de liste et ne modifie qu'une
ligne existante ; toute écriture passe par des fichiers temporaires.
"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np

from sowhen import config

DOCS = config.RAG_DIR / "documents.json"
NPZ = config.RAG_DIR / "embeddings.npz"
BAK = config.RAG_DIR / "embeddings.npz.bak"
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _utf8_console():
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _load():
    docs = json.loads(DOCS.read_text(encoding="utf-8"))
    z = np.load(NPZ)
    emb = z["embeddings"].astype("float32")
    emb_c = z["embeddings_content"].astype("float32")
    if not (len(docs) == len(emb) == len(emb_c)):
        sys.exit(f"désaligné : {len(docs)} docs, {len(emb)} embeddings, "
                 f"{len(emb_c)} embeddings_content — corriger avant toute édition")
    return docs, emb, emb_c


def _atomic(path, write):
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=path.suffix)
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _save(docs, emb, emb_c, backup=True):
    if backup:
        shutil.copyfile(NPZ, BAK)

    def w_npz(tmp):
        with open(tmp, "wb") as f:
            np.savez_compressed(f, embeddings=emb, embeddings_content=emb_c)

    def w_json(tmp):
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(docs, ensure_ascii=False, indent=2))

    _atomic(NPZ, w_npz)
    _atomic(DOCS, w_json)


def _encode(texts, contents):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(config.EMBEDDER_DIR), device="cpu")
    ev = model.encode(texts, normalize_embeddings=True).astype("float32")
    evc = model.encode(contents, normalize_embeddings=True).astype("float32")
    return ev, evc


def _text_for(doc):
    return f"Question associée : {doc['question']}\nRéponse / extrait : {doc['content']}"


def _read_content(args):
    if args.content_file:
        return args.content_file.read().strip()
    return (args.content or "").strip()


def cmd_list(args):
    docs, _, _ = _load()
    rx = re.compile(args.grep, re.IGNORECASE) if args.grep else None
    shown = 0
    for i, d in enumerate(docs):
        hay = " ".join((d.get("id", ""), d.get("question", ""), d.get("content", "")))
        if rx and not rx.search(hay):
            continue
        print(f"{i:5d}  {d.get('id', '?'):28s}  {d.get('question', '')[:90]}")
        if args.full:
            print("       " + d.get("content", "").replace("\n", "\n       "))
        shown += 1
        if shown >= args.limit:
            break
    print(f"— {shown} fiche(s) affichée(s) sur {len(docs)}")


def cmd_add(args):
    if not ID_RE.match(args.id):
        sys.exit("id invalide : minuscules, chiffres, '-' ou '_' uniquement")
    content = _read_content(args)
    if not (args.question and content):
        sys.exit("--question et --content (ou --content-file) sont obligatoires")
    docs, emb, emb_c = _load()
    if any(d.get("id") == args.id for d in docs):
        sys.exit(f"id déjà présent : {args.id} (utiliser edit)")

    doc = {
        "id": args.id,
        "question": args.question.strip(),
        "content": content,
        "text": "",
        "row_id": max((d.get("row_id") or 0) for d in docs) + 1,
        "part_id": 0,
    }
    doc["text"] = _text_for(doc)
    ev, evc = _encode([doc["text"]], [doc["content"]])
    docs.append(doc)
    _save(docs, np.vstack([emb, ev]), np.vstack([emb_c, evc]))
    print(f"ajouté : {doc['id']} (index {len(docs) - 1}, total {len(docs)})")


def cmd_edit(args):
    content = _read_content(args)
    if args.question is None and not content:
        sys.exit("rien à modifier : fournir --question et/ou --content")
    docs, emb, emb_c = _load()
    try:
        idx = next(i for i, d in enumerate(docs) if d.get("id") == args.id)
    except StopIteration:
        sys.exit(f"id inconnu : {args.id} (utiliser add)")
    doc = docs[idx]
    if args.question is not None:
        doc["question"] = args.question.strip()
    if content:
        doc["content"] = content
    doc["text"] = _text_for(doc)
    ev, evc = _encode([doc["text"]], [doc["content"]])
    emb[idx], emb_c[idx] = ev[0], evc[0]
    _save(docs, emb, emb_c)
    print(f"modifié : {doc['id']} (index {idx})")


def cmd_check(args):
    docs, emb, emb_c = _load()
    errors, warnings = [], []

    ids = [d.get("id") for d in docs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        errors.append(f"ids dupliqués : {', '.join(dupes)}")
    for i, d in enumerate(docs):
        missing = [k for k in ("id", "question", "text", "content") if not d.get(k)]
        if missing:
            errors.append(f"[{i}] {d.get('id', '?')} : champ(s) vide(s) {missing}")
        elif d["text"] != _text_for(d):
            warnings.append(f"[{i}] {d['id']} : 'text' ne correspond pas à question+content")
    if emb.shape[1] != 384 or emb_c.shape[1] != 384:
        errors.append(f"dimensions inattendues : {emb.shape}, {emb_c.shape}")
    for name, m in (("embeddings", emb), ("embeddings_content", emb_c)):
        norms = np.linalg.norm(m, axis=1)
        bad = int(np.sum(np.abs(norms - 1.0) > 0.01))
        if bad:
            warnings.append(f"{name} : {bad} vecteur(s) non normalisé(s)")
    zeros = int(np.sum(np.all(emb == 0, axis=1)) + np.sum(np.all(emb_c == 0, axis=1)))
    if zeros:
        errors.append(f"{zeros} vecteur(s) nul(s)")

    print(f"{len(docs)} fiches, {emb.shape} embeddings, "
          f"norme moyenne {float(np.linalg.norm(emb, axis=1).mean()):.3f}")
    print(f"backup : {'oui' if BAK.exists() else 'non'} ({BAK.name})")
    for w in warnings:
        print("AVERTISSEMENT :", w)
    for e in errors:
        print("ERREUR :", e)

    if args.query:
        from sowhen import rag

        _, docs2 = rag.load_rag()
        hits = rag.retrieve(args.query, rag.get_embedder(), {"full": emb, "content": emb_c},
                            docs2, top_k=args.top_k)
        print("\ntop requête :", args.query)
        for h in hits:
            print(f"  {h['cos']:.3f}  {h['id']}")

    if errors:
        sys.exit(1)
    print("OK" if not warnings else "OK (avec avertissements)")


def main():
    _utf8_console()
    ap = argparse.ArgumentParser(description="Gestion du RAG SoWhen?")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="lister les fiches")
    p.add_argument("--grep", help="filtre regex sur id/question/content")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--full", action="store_true", help="afficher aussi le contenu")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("add", help="ajouter une fiche en fin d'index")
    p.add_argument("--id", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--content")
    p.add_argument("--content-file", type=argparse.FileType("r", encoding="utf-8"))
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("edit", help="modifier une fiche existante")
    p.add_argument("--id", required=True)
    p.add_argument("--question")
    p.add_argument("--content")
    p.add_argument("--content-file", type=argparse.FileType("r", encoding="utf-8"))
    p.set_defaults(func=cmd_edit)

    p = sub.add_parser("check", help="vérifier l'intégrité de l'index")
    p.add_argument("--query", help="teste aussi une requête de recherche")
    p.add_argument("--top-k", type=int, default=5)
    p.set_defaults(func=cmd_check)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
