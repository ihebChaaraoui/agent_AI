# -*- coding: utf-8 -*-
"""Entraînement LoRA v6 sur le jeu rendu au format RAG (data/sft/train.jsonl).

Les exemples sont les prompts exacts de l'API (extraits, historique, règles de
style) suivis de la réponse attendue ; seule cette dernière réponse porte la
perte. Réglages v6 et raisons : docs/entrainement-v6.md.

    python -m sowhen.cli train                       # réglages v6 (GPU 12 Go et plus)
    python -m sowhen.cli train --preset 8gb          # seq 2048, r 8, train.2048.jsonl
    python -m sowhen.cli train --max-steps 2         # essai à blanc (VRAM, export)
    python -m sowhen.cli train --check-only          # masque des labels, sur CPU
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

from . import config
from .data import check_encoding, encode_example, load_conversations

SFT_DIR = config.ROOT / "data" / "sft"
TOKENIZER_DIR = config.MODELS_DIR / "Llama-3.2-3B-Instruct-config-only"

DEFAULTS = {
    "train": SFT_DIR / "train.jsonl", "eval": SFT_DIR / "eval.jsonl",
    "seq": 3072, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "lr": 1e-4, "warmup": 0.06, "accum": 8, "epochs": 3.0,
    "eval_steps": 50, "patience": 3,
    "out": config.ROOT / "sowhen-lora-adapter-v6",
}
PRESETS = {
    "8gb": {"seq": 2048, "lora_r": 8, "lora_alpha": 16,
            "train": SFT_DIR / "train.2048.jsonl", "eval": SFT_DIR / "eval.2048.jsonl"},
}


def add_arguments(t):
    t.add_argument("--preset", choices=sorted(PRESETS),
                   help="8gb : seq 2048, r 8, exemples raccourcis (train.2048.jsonl)")
    t.add_argument("--train", type=Path, help=f"défaut : {DEFAULTS['train']}")
    t.add_argument("--eval", type=Path, help=f"défaut : {DEFAULTS['eval']}")
    t.add_argument("--seq", type=int, help="longueur max (défaut 3072)")
    t.add_argument("--lora-r", type=int, help="rang LoRA (défaut 16)")
    t.add_argument("--lora-alpha", type=int, help="alpha LoRA (défaut 32)")
    t.add_argument("--lora-dropout", type=float, help="dropout LoRA (défaut 0,05)")
    t.add_argument("--lr", type=float, help="taux d'apprentissage (défaut 1e-4)")
    t.add_argument("--warmup", type=float, help="part de warmup (défaut 0,06)")
    t.add_argument("--accum", type=int, help="accumulation de gradient (défaut 8)")
    t.add_argument("--epochs", type=float, help="époques max (défaut 3)")
    t.add_argument("--eval-steps", type=int, help="évaluation tous les N pas (défaut 50)")
    t.add_argument("--patience", type=int, help="arrêt après N évaluations sans progrès (défaut 3)")
    t.add_argument("--out", type=Path, help="dossier de l'adaptateur (défaut sowhen-lora-adapter-v6)")
    t.add_argument("--model", default=None,
                   help="modèle de base (défaut : unsloth/Llama-3.2-3B-Instruct-bnb-4bit "
                        "ou SOWHEN_BASE_MODEL)")
    t.add_argument("--max-steps", type=int, default=-1,
                   help="arrêt après N pas : essai à blanc (pic de VRAM, sauvegarde, export)")
    t.add_argument("--check-only", action="store_true",
                   help="vérifier longueurs et masque des labels sur CPU, sans entraîner")
    t.add_argument("--optim", default="adamw_8bit")


def resolve(args):
    cfg = dict(DEFAULTS)
    if args.preset:
        cfg.update(PRESETS[args.preset])
    for key in DEFAULTS:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    return cfg


def encode_all(tokenizer, rows, seq_len, label):
    """Encode et vérifie chaque exemple ; arrêt si l'un dépasse seq_len ou si
    son masque est faux (le jeu est rendu pour tenir : rien n'est coupé ici)."""
    encoded, errors, lengths = [], [], []
    for i, row in enumerate(rows):
        enc = encode_example(tokenizer, row["messages"])
        errs = check_encoding(tokenizer, row["messages"], enc)
        n = len(enc["input_ids"])
        lengths.append(n)
        if n > seq_len:
            errs.append(f"{n} tokens > {seq_len}")
        if errs:
            errors.append((row["meta"].get("example_id", i), errs))
        encoded.append({"input_ids": enc["input_ids"], "labels": enc["labels"]})
    arr = np.array(lengths)
    print(f"{label} : {len(rows)} exemples | tokens min/médiane/p95/max : "
          f"{arr.min()} / {int(np.median(arr))} / {int(np.percentile(arr, 95))} / {arr.max()}")
    if errors:
        for eid, errs in errors[:20]:
            print(f"  {eid} : {'; '.join(errs)}")
        sys.exit(f"{len(errors)} exemple(s) invalide(s) dans {label} : relancer "
                 "python -m sowhen.sft.build (ou --preset 8gb avec train.2048.jsonl).")
    return encoded


def show_first(tokenizer, rows, encoded):
    enc = encoded[0]
    kept = [t for t in enc["labels"] if t != -100]
    print("\nPremier exemple — fin du prompt :")
    prompt_ids = enc["input_ids"][:len(enc["input_ids"]) - len(kept)]
    print("  …" + tokenizer.decode(prompt_ids[-60:]).replace("\n", "⏎"))
    print("Labels (réponse apprise) :")
    print("  " + tokenizer.decode(kept).replace("\n", "⏎"))


def cmd_train(args):
    cfg = resolve(args)
    for key in ("train", "eval"):
        if not Path(cfg[key]).exists():
            sys.exit(f"{cfg[key]} absent : lancer d'abord python -m sowhen.sft.build")
    train_rows = load_conversations(cfg["train"])
    eval_rows = load_conversations(cfg["eval"])
    print("Réglages :", json.dumps({k: str(v) for k, v in cfg.items()}, ensure_ascii=False))

    if args.check_only:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
        enc = encode_all(tokenizer, train_rows, cfg["seq"], "train")
        encode_all(tokenizer, eval_rows, cfg["seq"], "eval")
        show_first(tokenizer, train_rows, enc)
        print("\nMasque des labels vérifié : réponse + <|eot_id|> seuls, un BOS.")
        return

    from .model import load_model, require_gpu
    torch = require_gpu(min_free_gib=5.0)
    import unsloth  # noqa: F401  — doit précéder trl / transformers / peft
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from transformers import (DataCollatorForSeq2Seq, EarlyStoppingCallback, Trainer,
                              TrainingArguments)

    model, tokenizer, use_bf16 = load_model(cfg["seq"], model_name=args.model)
    train_enc = encode_all(tokenizer, train_rows, cfg["seq"], "train")
    eval_enc = encode_all(tokenizer, eval_rows, cfg["seq"], "eval")
    show_first(tokenizer, train_rows, train_enc)
    if args.max_steps > 0:
        # Essai à blanc : les exemples les plus longs d'abord, pour mesurer le pic de VRAM.
        train_enc = sorted(train_enc, key=lambda e: -len(e["input_ids"]))[:args.max_steps
                                                                          * cfg["accum"]]
        eval_enc = sorted(eval_enc, key=lambda e: -len(e["input_ids"]))[:4]

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        # Le convertisseur GGUF n'écrit que alpha : rsLoRA changerait l'échelle.
        use_rslora=False,
    )
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train_enc) / cfg["accum"])
    print(f"Pas par époque : {steps_per_epoch} | époques max : {cfg['epochs']}")
    out = Path(cfg["out"])
    targs = TrainingArguments(
        output_dir=str(config.TRAIN_DIR),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg["accum"],
        num_train_epochs=cfg["epochs"],
        max_steps=args.max_steps,
        learning_rate=cfg["lr"],
        lr_scheduler_type="cosine",
        warmup_ratio=cfg["warmup"],
        weight_decay=0.01,
        max_grad_norm=0.3,
        optim=args.optim,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=cfg["eval_steps"],
        save_strategy="steps",
        save_steps=cfg["eval_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        group_by_length=True,
        remove_unused_columns=False,
        seed=3407,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=Dataset.from_list(train_enc),
        eval_dataset=Dataset.from_list(eval_enc),
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True,
                                             label_pad_token_id=-100),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg["patience"])],
    )

    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    print(result)
    final = trainer.evaluate()
    print("Évaluation finale :", final)
    peak = round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2)
    print("Pic VRAM réservé (Gio) :", peak)

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    (out / "sowhen_train.json").write_text(json.dumps({
        "settings": {k: str(v) for k, v in cfg.items()},
        "train_examples": len(train_enc), "eval_examples": len(eval_enc),
        "max_steps": args.max_steps, "eval": final, "peak_vram_gib": peak,
        "best_checkpoint": trainer.state.best_model_checkpoint,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Adaptateur sauvegardé :", out)
