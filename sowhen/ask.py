# -*- coding: utf-8 -*-
"""Inférence RAG côté transformers 4-bit (commandes `ask` et `retrieve`)."""

from . import config
from .data import load_eval
from .model import build_inputs, load_model, require_gpu
from .rag import get_embedder, load_rag, retrieve
from .textcheck import unverified_numbers


def cmd_ask(args):
    require_gpu(min_free_gib=2.6)
    import unsloth  # noqa: F401
    import torch

    emb, docs = load_rag()
    embedder = get_embedder()
    model, tokenizer, _ = load_model(args.seq, for_inference=True)

    if args.eval_file:
        items = load_eval(args.eval_file)
    else:
        qs = args.question or ["Quels sont les domaines d'expertise de SoWhen?"]
        items = [{"question": q} for q in qs]

    for item in items:
        q = item["question"]
        max_new = int(item.get("max_new_tokens") or args.max_new_tokens)
        hits = retrieve(q, embedder, emb, docs, top_k=args.top_k)
        print("\n" + "=" * 78)
        if item.get("id"):
            print(f"[{item['id']}] {item.get('category', '')} | ligne dataset : {item.get('source_row')}")
        print("QUESTION :", q)
        if not hits:
            print("RÉPONSE : Je ne dispose pas de sources suffisantes pour répondre.")
            continue

        best = max(h["cos"] for h in hits)
        if best < args.min_score:
            print(f"(garde-fou : similarité max {best:.3f} < {args.min_score:.2f} — "
                  "aucun extrait pertinent, génération court-circuitée)")
            print("RÉPONSE :", config.GUARDRAIL_REFUSAL)
            print("SOURCES :", [(h["id"], round(h["score"], 3)) for h in hits])
            if item.get("expected"):
                print("ATTENDU :", item["expected"])
                print("CRITÈRE :", item.get("check", ""))
            continue

        inputs = build_inputs(tokenizer, q, hits)
        dropped = 0
        while inputs.shape[-1] > args.seq and len(hits) > 1:
            hits.pop()
            dropped += 1
            inputs = build_inputs(tokenizer, q, hits)
        if inputs.shape[-1] > args.seq:
            inputs = inputs[:, -args.seq:]
        if dropped:
            print(f"(contexte réduit : {dropped} source(s) écartée(s) pour tenir dans {args.seq} tokens)")

        inputs = inputs.to(model.device)
        with torch.inference_mode():
            out = model.generate(
                input_ids=inputs,
                max_new_tokens=max_new,
                do_sample=False,
                repetition_penalty=args.repetition_penalty,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)
        print(f"PROMPT : {inputs.shape[-1]} tokens | générés : {out.shape[-1] - inputs.shape[-1]}/{max_new}")
        print("RÉPONSE :", answer)
        unverified = unverified_numbers(answer, " ".join(h["text"] for h in hits))
        if unverified:
            print("VÉRIF : " + f"{len(unverified)} nombre(s) non trouvé(s) dans les extraits -> "
                  + ", ".join(sorted(set(unverified))))
        print("SOURCES :", [(h["id"], round(h["score"], 3)) for h in hits])
        if item.get("expected"):
            if item.get("expected_sources"):
                got = {h["id"] for h in hits}
                found = [s for s in item["expected_sources"] if s in got]
                print("SOURCES ATTENDUES :", item["expected_sources"], "| rappelées :", found or "aucune")
            print("ATTENDU :", item["expected"])
            print("CRITÈRE :", item.get("check", ""))


def cmd_retrieve(args):
    emb, docs = load_rag()
    embedder = get_embedder()
    hits = retrieve(args.question[0], embedder, emb, docs, top_k=args.top_k)
    print("Question :", args.question[0])
    for h in hits:
        print(f"\nScore : {h['score']:.3f} | ID : {h['id']}")
        print(h["text"][:700])
