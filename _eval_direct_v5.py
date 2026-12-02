# -*- coding: utf-8 -*-
"""Génération directe de l'adapter v5, sans bloc d'extraits RAG.

Le lot Desktop\\studio est un SFT question -> réponse : aucun de ses prompts ne
contient d'extraits. `ask` impose au contraire un bloc de 7 sources, ce qui est
hors distribution pour cet adapter. Ce script mesure donc la distribution réelle
d'entraînement, sur les questions jamais vues (test 36 + grille 27).

Contrôle automatique des nombres : toute valeur chiffrée de la réponse absente du
corpus complet est signalée. Les entités, elles, se relisent à la main.
"""

import json
import re
import sys

import sowhen_local as m

m.set_cite_sources(False)  # même symétrie que train --no-cite

import torch
from unsloth import FastLanguageModel  # noqa: E402

EVAL = m.ROOT / "sowhen_eval.jsonl"
TEST = m.Path(r"C:\Users\Hokag\Desktop\studio\sowhen_test.jsonl")
MAX_NEW = 200


def questions(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("question"):
                out.append(item)
                continue
            msgs = item.get("messages") or []
            users = [x["content"] for x in msgs if x.get("role") == "user"]
            if users:
                out.append({"question": users[-1]})
    return out


def main():
    m.require_gpu(min_free_gib=2.6)
    model, tokenizer, _ = m.load_model(m.INFER_SEQ_LEN, for_inference=True)
    FastLanguageModel.for_inference(model)

    docs = json.loads((m.RAG_DIR / "documents.json").read_text(encoding="utf-8"))
    corpus = " ".join(d.get("content") or d.get("text") or "" for d in docs)
    corpus_nums = set(re.findall(r"\d+(?:[.,]\d+)?", corpus.replace("\u202f", " ")))

    items = [("GRILLE", it) for it in questions(EVAL)] + [("TEST", it) for it in questions(TEST)]
    print(f"Questions : {len(items)} (grille {len(items) - 36} + test 36)", flush=True)

    flagged = 0
    for kind, item in items:
        q = item["question"]
        msgs = [
            {"role": "system", "content": m.system_prompt()},
            {"role": "user", "content": q},
        ]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(
                input_ids=ids["input_ids"],
                attention_mask=ids["attention_mask"],
                max_new_tokens=MAX_NEW,
                do_sample=False,
                repetition_penalty=1.15,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True)

        nums = [n for n in re.findall(r"\d+(?:[.,]\d+)?", answer)
                if n not in corpus_nums and n.rstrip("0").rstrip(".") not in corpus_nums]
        if nums:
            flagged += 1

        print("\n" + "=" * 78)
        print(f"[{kind}] {item.get('id', '')} {item.get('category', '')}".strip())
        print("QUESTION :", q)
        print("RÉPONSE :", answer.strip())
        if nums:
            print("VÉRIF : nombre(s) absent(s) du corpus ->", ", ".join(sorted(set(nums))))
        if item.get("expected"):
            print("ATTENDU :", item["expected"])
        sys.stdout.flush()

    print(f"\nBilan numérique : {flagged}/{len(items)} réponses contiennent un nombre absent du corpus.")


if __name__ == "__main__":
    main()
