# -*- coding: utf-8 -*-
"""Chemins et réglages partagés du projet SoWhen?.

Reconstruit à partir des usages du reste du dépôt : chemins GGUF/RAG, seuil de
retrieval (0,61), port du serveur (8091), invite système lue dans le corpus
d'entraînement du studio.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RAG_DIR = ROOT / "sowhen-rag"
GGUF_DIR = ROOT / "sowhen-gguf"
TRAIN_DIR = ROOT / "sowhen-train-out"

EMBEDDER_DIR = MODELS_DIR / "paraphrase-multilingual-MiniLM-L12-v2"
BASE_MODEL_4BIT = MODELS_DIR / "Llama-3.2-3B-Instruct-bnb-4bit"

# Binaire llama-server (build Unsloth) et base Q4_K_M présents sur cette machine.
SERVER_EXE = Path(r"C:\Users\TAKOS-Dev\.unsloth\llama.cpp\build\bin\Release\llama-server.exe")
CUDA_DLL_DIR = r"C:\Users\TAKOS-Dev\.unsloth\studio\unsloth_studio\Lib\site-packages\torch\lib"
BASE_GGUF = Path(r"C:\Users\TAKOS-Dev\.ollama\models\Llama-3.2-3B-Instruct-Q4_K_M.gguf")
# Adaptateur servi : v5 par défaut ; SOWHEN_LORA=sowhen-lora-adapter-v6.gguf
# (nom de fichier dans sowhen-gguf/, ou chemin complet) pour passer à un autre.
LORA_GGUF = GGUF_DIR / os.environ.get("SOWHEN_LORA", "sowhen-lora-adapter-v5.gguf")

# Japonais : par défaut, réponse générée en français puis traduite (LoRA coupé).
# SOWHEN_JA_DIRECT=1 : le modèle répond directement en japonais (adaptateur v6,
# entraîné sur des réponses japonaises).
JA_DIRECT = os.environ.get("SOWHEN_JA_DIRECT", "0") == "1"

# Question de l'utilisateur corrigée (orthographe, grammaire, écriture SMS) par le
# modèle de base avant le routage et la recherche ; SOWHEN_CORRECT=0 pour couper.
CORRECT_QUESTIONS = os.environ.get("SOWHEN_CORRECT", "1") == "1"

# Appels au modèle (/v1/chat/completions) : « langchain » (ChatOpenAI) ou « http »
# (urllib, client d'origine). Sans langchain-openai installé, repli sur http.
LLM_BACKEND = os.environ.get("SOWHEN_LLM", "langchain").strip().lower()

GGUF_PORT = int(os.environ.get("GGUF_PORT", "8091"))
MIN_RETRIEVAL_SCORE = 0.61

SYSTEM_PROMPT = (
    "Tu es l'assistant officiel de SoWhen?, le studio français spécialisé des "
    "expériences interactives et de la 3D temps réel (Unreal Engine, XR, virtual "
    "production, dispositifs phygitaux). Tu réponds uniquement à partir des "
    "informations officielles de SoWhen? que tu connais, de façon factuelle et "
    "concise. Tu réponds dans la langue de la question. Si une information ne fait "
    "pas partie des données officielles de SoWhen?, tu le dis clairement au lieu "
    "d'inventer."
)

# Désactivé par défaut : l'API n'appelle jamais set_cite_sources, et la consigne
# « termine par Sources : » faisait écrire au modèle des lignes « Sources : qa_… »
# que _strip_meta devait ensuite retirer. Le jeu v6 est rendu sans elle.
_CITE = False


def set_cite_sources(enabled):
    global _CITE
    _CITE = bool(enabled)


def system_prompt():
    if not _CITE:
        return SYSTEM_PROMPT
    return SYSTEM_PROMPT + (
        "\n\nAppuie chaque affirmation sur les extraits fournis et termine par "
        "« Sources : » avec les identifiants utilisés."
    )
