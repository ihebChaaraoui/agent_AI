# -*- coding: utf-8 -*-
"""Interface en ligne de commande : train / export-gguf / evaluate / ask / retrieve.

Chaque sous-commande importe son module à l'exécution : `train --help` ne
charge ni torch ni le RAG, et un module absent ne bloque pas les autres.
"""

import argparse
import importlib
import os

from . import config


def _lazy(module, func):
    def run(args):
        return getattr(importlib.import_module(f"sowhen.{module}"), func)(args)
    return run


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--online", action="store_true",
                        help="autoriser les requêtes HF Hub (lève le mode hors-ligne)")

    p = argparse.ArgumentParser(description="SoWhen? — LoRA + RAG local")
    sub = p.add_subparsers(dest="cmd", required=True)

    from .train import add_arguments as train_args  # léger : pas d'import torch
    t = sub.add_parser("train", parents=[common], help="entraînement LoRA v6 (GPU)")
    train_args(t)
    t.set_defaults(func=_lazy("train", "cmd_train"))

    from .export_gguf import add_arguments as export_args
    e = sub.add_parser("export-gguf", parents=[common],
                       help="adaptateur PEFT -> GGUF pour llama.cpp")
    export_args(e)
    e.set_defaults(func=_lazy("export_gguf", "cmd_export_gguf"))

    from .evaluate import build_parser as eval_parser
    eval_parser(sub)

    a = sub.add_parser("ask", parents=[common], help="RAG + génération transformers (GPU)")
    a.add_argument("question", nargs="*")
    a.add_argument("--seq", type=int, default=config.INFER_SEQ_LEN)
    a.add_argument("--top-k", type=int, default=7)
    a.add_argument("--max-new-tokens", type=int, default=300)
    a.add_argument("--eval-file", default=None,
                   help="JSONL d'évaluation (id/category/question/expected)")
    a.add_argument("--min-score", type=float, default=config.MIN_RETRIEVAL_SCORE)
    a.add_argument("--repetition-penalty", type=float, default=1.15)
    a.set_defaults(func=_lazy("ask", "cmd_ask"))

    q = sub.add_parser("retrieve", parents=[common], help="teste la recherche seule (CPU)")
    q.add_argument("question", nargs="+")
    q.add_argument("--top-k", type=int, default=4)
    q.set_defaults(func=_lazy("ask", "cmd_retrieve"))

    args = p.parse_args()
    if getattr(args, "online", False):
        os.environ["HF_HUB_OFFLINE"] = "0"
    args.func(args)


if __name__ == "__main__":
    main()
