# -*- coding: utf-8 -*-
"""Interface en ligne de commande : train / rag / ask / retrieve / export / stats."""

import argparse
import os

from . import config
from .ask import cmd_ask, cmd_retrieve
from .export import cmd_export, cmd_stats
from .rag import cmd_rag
from .train import cmd_train


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--online", action="store_true",
                        help="autoriser les requêtes HF Hub (lève le mode hors-ligne)")
    common.add_argument("--no-cite", action="store_true",
                        help="ne pas exiger la citation des identifiants d'extraits, ni au "
                             "SFT ni à l'inférence (lot "
                             "Desktop\\studio\\sowhen_corrige : aucune de ses réponses ne cite)")

    p = argparse.ArgumentParser(description="SoWhen? AI — QLoRA + RAG local (RTX 3050 4 Go)")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", parents=[common], help="fine-tune QLoRA (nécessite le GPU libre)")
    t.add_argument("--seq", type=int, default=config.DEFAULT_SEQ_LEN)
    t.add_argument("--messages", nargs="+", default=None,
                   help="un ou plusieurs JSONL au format {\"messages\":[…]} (format "
                        "Desktop\\studio). Remplace le corpus Alpaca + sowhen_sft_extra : "
                        "la conversation est gardée entière, un exemple par ligne du fichier")
    t.add_argument("--epochs", type=float, default=2)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--lora-r", type=int, default=config.LORA_R,
                   help="rang LoRA (8 = adapter v5 ; 32 pour la mémorisation closed-book)")
    t.add_argument("--accum", type=int, default=16)
    t.add_argument("--optim", default="adamw_8bit")
    t.add_argument("--holdout-eval", default=str(config.ROOT / "sowhen_eval.jsonl"),
                   help="JSONL d'évaluation dont les source_row sont forcés hors du train "
                        "(vide ou absent = split seed=42 simple)")
    t.set_defaults(func=cmd_train)

    r = sub.add_parser("rag", parents=[common], help="construit l'index (CPU seul, aucune VRAM)")
    r.add_argument("--batch-size", type=int, default=32)
    r.set_defaults(func=cmd_rag)

    a = sub.add_parser("ask", parents=[common], help="RAG + génération (nécessite le GPU libre)")
    a.add_argument("question", nargs="*")
    a.add_argument("--seq", type=int, default=config.INFER_SEQ_LEN)
    a.add_argument("--top-k", type=int, default=7,
                   help="7 = le premier rang où « Multivert est le studio hybride de "
                        "SoWhen? » (qa_1033_part_0) entre dans le bloc ; mesuré sur les "
                        "27 items + S05/S09/S10 : à 6 la réponse est inventée, à 8 des "
                        "réponses-fleuves perdent les chiffres (H06, E02)")
    a.add_argument("--max-new-tokens", type=int, default=300)
    a.add_argument("--eval-file", default=None,
                   help="JSONL d'évaluation (id/category/question/expected) : évite la casse "
                        "des accents par l'argv Windows")
    a.add_argument("--min-score", type=float, default=config.MIN_RETRIEVAL_SCORE,
                   help="sous ce score max de similarité, refuse sans générer (0 = désactivé)")
    a.add_argument("--repetition-penalty", type=float, default=1.15,
                   help="1,08 laissait E02 boucler 10 fois sur le même titre d'extrait")
    a.set_defaults(func=cmd_ask)

    q = sub.add_parser("retrieve", parents=[common], help="teste la recherche seule (CPU)")
    q.add_argument("question", nargs="+")
    q.add_argument("--top-k", type=int, default=4)
    q.set_defaults(func=cmd_retrieve)

    e = sub.add_parser("export", parents=[common], help="archive les artefacts")
    e.add_argument("--seq", type=int, default=config.DEFAULT_SEQ_LEN)
    e.add_argument("--top-k", type=int, default=4)
    e.set_defaults(func=cmd_export)

    s = sub.add_parser("stats", parents=[common], help="état du dataset et des artefacts (CPU)")
    s.set_defaults(func=cmd_stats)

    args = p.parse_args()
    if getattr(args, "no_cite", False):
        config.set_cite_sources(False)
    if getattr(args, "online", False):
        os.environ["HF_HUB_OFFLINE"] = "0"
    args.func(args)
