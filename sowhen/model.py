# -*- coding: utf-8 -*-
"""Chargement du modèle (Unsloth, 4 bits) pour l'entraînement et l'inférence transformers.

Le modèle de base est Llama 3.2 3B **Instruct** : c'est lui que sert llama.cpp
(Llama-3.2-3B-Instruct-Q4_K_M.gguf), l'adaptateur doit donc être appris dessus.
`SOWHEN_BASE_MODEL` peut désigner un dossier local ou un identifiant du Hub.
"""

import os
import sys

from . import config

DEFAULT_BASE = os.environ.get("SOWHEN_BASE_MODEL", "unsloth/Llama-3.2-3B-Instruct-bnb-4bit")


def require_gpu(min_free_gib=0.0):
    """Arrête avec un message clair si CUDA manque ou si la VRAM libre est trop faible."""
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA indisponible : l'entraînement et l'inférence transformers exigent un GPU NVIDIA.")
    free, total = torch.cuda.mem_get_info()
    free_gib = free / 1024 ** 3
    print(f"GPU : {torch.cuda.get_device_name(0)} | VRAM libre {free_gib:.1f} / "
          f"{total / 1024 ** 3:.1f} Gio")
    if free_gib < min_free_gib:
        sys.exit(f"VRAM libre insuffisante ({free_gib:.1f} Gio < {min_free_gib} Gio) : "
                 "arrêter llama-server ou l'API avant de lancer.")
    return torch


def base_model_name():
    local = config.BASE_MODEL_4BIT
    if (local / "config.json").exists():
        return str(local)
    return DEFAULT_BASE


def load_model(seq_len, for_inference=False, model_name=None, adapter=None):
    """(model, tokenizer, use_bf16). `adapter` : dossier PEFT à charger (inférence)."""
    import torch
    from unsloth import FastLanguageModel

    name = adapter or model_name or base_model_name()
    use_bf16 = torch.cuda.is_bf16_supported()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=name,
        max_seq_length=seq_len,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        load_in_4bit=True,
    )
    if tokenizer.chat_template is None:
        sys.exit(f"{name} n'a pas de chat template : utiliser la version Instruct du modèle.")
    if for_inference:
        FastLanguageModel.for_inference(model)
    print(f"Modèle : {name} | seq {seq_len} | {'bf16' if use_bf16 else 'fp16'}")
    return model, tokenizer, use_bf16


def build_inputs(tokenizer, question, hits, lang="fr", register=None):
    """Prompt RAG identique à celui de l'API (rag_messages), tokenisé."""
    from .chat_gguf import rag_messages

    messages = rag_messages(question, hits, lang=lang, register=register)
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                         return_tensors="pt")
