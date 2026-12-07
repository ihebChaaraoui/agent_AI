# -*- coding: utf-8 -*-
"""Chargement des jeux (évaluation, SFT au format messages), prompt RAG et labels."""

import json
from pathlib import Path


def load_eval(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def rag_user_prompt(question, context):
    return (f"Extraits officiels de SoWhen? :\n\n{context}\n\n"
            f"Question : {question}")


def load_conversations(paths):
    """Lignes {"messages": [...], "meta": {...}} de un ou plusieurs JSONL.
    Le dernier message doit être la réponse de l'assistant à apprendre."""
    rows = []
    for path in [paths] if isinstance(paths, (str, Path)) else paths:
        for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("messages")
            if not msgs or msgs[-1]["role"] != "assistant":
                raise ValueError(f"{path}:{n} : le dernier message doit venir de l'assistant")
            rows.append({"messages": msgs, "meta": row.get("meta", {})})
    return rows


def encode_example(tokenizer, messages):
    """input_ids et labels : seul le dernier tour de l'assistant (+ <|eot_id|>)
    porte la perte. Le prompt est rendu par le chat template du tokenizer, comme
    llama.cpp le fait à l'inférence (mêmes en-têtes, même BOS unique)."""
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False,
                                           add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("le rendu du dernier tour ne prolonge pas le prompt")
    completion = full[len(prompt):]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + completion_ids,
            "labels": [-100] * len(prompt_ids) + completion_ids,
            "prompt_tokens": len(prompt_ids), "completion": completion}


def check_encoding(tokenizer, messages, enc):
    """Erreurs du masque : labels = réponse + <|eot_id|>, un seul BOS."""
    errs = []
    ids, labels = enc["input_ids"], enc["labels"]
    bos = tokenizer.bos_token_id
    if ids[0] != bos:
        errs.append("le prompt ne commence pas par BOS")
    if ids.count(bos) != 1:
        errs.append(f"{ids.count(bos)} BOS (attendu : 1)")
    kept = [t for t in labels if t != -100]
    # Sans nettoyage : il retirerait l'espace français avant « ! » et « ? ».
    decoded = tokenizer.decode(kept, clean_up_tokenization_spaces=False)
    expected = messages[-1]["content"].strip() + "<|eot_id|>"
    if decoded != expected:
        errs.append(f"labels décodés ≠ réponse : {decoded[:80]!r} / {expected[:80]!r}")
    return errs
