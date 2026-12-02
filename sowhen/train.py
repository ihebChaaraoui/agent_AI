# -*- coding: utf-8 -*-
"""Entraînement QLoRA (SFT) sur le corpus Alpaca ou un lot au format messages."""

import sys
from pathlib import Path

import numpy as np

from . import config
from .data import load_conversations, load_eval, load_rows, to_messages
from .model import load_model, require_gpu


def load_holdout_rows(path, n_corpus):
    """Lignes du dataset à exclure du train parce qu'elles portent un item d'évaluation."""
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        print(f"Holdout ignoré, fichier absent : {p}")
        return set()
    rows = set()
    for item in load_eval(p):
        sr = item.get("source_row")
        if sr is None:
            continue
        sr = int(sr)
        # Les paires de refus sont ajoutées après le corpus : au-delà, source_row
        # ne pointe plus sur la même ligne.
        if sr >= n_corpus:
            sys.exit(f"source_row {sr} (item {item.get('id')}) hors corpus ({n_corpus} lignes).")
        rows.add(sr)
    print(f"Holdout évaluation : {len(rows)} lignes du corpus exclues du train ({p.name})")
    return rows


def cmd_train(args):
    torch = require_gpu()
    import unsloth  # noqa: F401  — doit précéder trl / transformers / peft
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset, concatenate_datasets

    seq_len = args.seq
    model, tokenizer, use_bf16 = load_model(seq_len)

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0,
        bias="none",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
    )
    model.print_trainable_parameters()

    if args.messages:
        convs = load_conversations(args.messages)
        rows = None
    else:
        rows = load_rows(with_refusal=True)
        convs = [to_messages(r) for r in rows]
    texts = [
        tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False)
        for c in convs
    ]
    lengths = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
    arr = np.array(lengths)
    print(f"\nExemples : {len(convs)}")
    print("Tokens — min / médiane / p95 / max :",
          int(arr.min()), int(np.median(arr)), int(np.percentile(arr, 95)), int(arr.max()))
    for lim in (384, 512, 768, 1024, 2048):
        print(f"  <= {lim:5d} : {int((arr <= lim).sum()):5d} / {len(arr)}")

    kept = [(i, t) for i, (t, n) in enumerate(zip(texts, lengths)) if n <= seq_len]
    keep = [t for _, t in kept]
    print(f"\nMAX_SEQ_LENGTH = {seq_len}")
    print(f"Conservés pour le SFT : {len(keep)} / {len(texts)}  (exclus : {len(texts) - len(keep)}, réservés au RAG)")
    if len(keep) < 20:
        sys.exit("Trop peu d'exemples tiennent dans MAX_SEQ_LENGTH. Essaie --seq 768 ou 1024.")

    # Les lignes sources du jeu d'évaluation sont forcées hors du train : ajouter
    # des exemples (paires de refus) recompose le split seed=42 et y faisait
    # basculer 12 des 20 lignes évaluées, ce qui faussait toute la mesure.
    # En format messages, ce repère numérique n'existe pas ; la tenue hors du train
    # des questions de val/test est vérifiée en amont (corriger_copies.py).
    if rows is None:
        holdout = set()
    else:
        holdout = load_holdout_rows(args.holdout_eval, n_corpus=len(rows))
    ho_items = [{"text": t} for i, t in kept if i in holdout]
    rest_items = [{"text": t} for i, t in kept if i not in holdout]
    split = Dataset.from_list(rest_items).train_test_split(test_size=0.10, seed=42)
    train_dataset = split["train"]
    eval_dataset = (concatenate_datasets([split["test"], Dataset.from_list(ho_items)])
                    if ho_items else split["test"])
    print(f"Train : {len(train_dataset)} | Validation : {len(eval_dataset)} "
          f"(dont {len(ho_items)} lignes de holdout évaluation)")

    cfg = SFTConfig(
        output_dir=str(config.TRAIN_DIR),
        dataset_text_field="text",
        max_length=seq_len,
        packing=False,

        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accum,

        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.03,
        weight_decay=0.01,
        lr_scheduler_type="cosine",

        optim=args.optim,
        fp16=not use_bf16,
        bf16=use_bf16,

        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        gradient_checkpointing=True,
        max_grad_norm=0.3,
        seed=3407,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part=config.USER_MARK,
        response_part=config.ASSISTANT_MARK,
    )

    batch = next(iter(trainer.get_train_dataloader()))
    valid_labels = int((batch["labels"] != -100).sum().item())
    print(f"\nLabels assistant non masqués (1er batch) : {valid_labels}")
    if valid_labels <= 0:
        sys.exit("Tous les labels sont masqués : vérifier le chat template et les séparateurs.")

    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    print(result)
    print("Évaluation finale :", trainer.evaluate())
    print("Pic VRAM réservé (GiB) :", round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2))

    config.ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(config.ADAPTER_DIR))
    tokenizer.save_pretrained(str(config.ADAPTER_DIR))
    print("Adapter sauvegardé :", config.ADAPTER_DIR)
