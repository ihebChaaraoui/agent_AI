# -*- coding: utf-8 -*-
"""API HTTP du RAG + LoRA SoWhen? (wrapper FastAPI autour de answer_one).

Le serveur llama.cpp reste interne (GGUF_HOST=llama) ; l'embedder et l'index
RAG sont chargés une seule fois au démarrage.
"""

import hashlib
import hmac
import os
import secrets
from contextlib import asynccontextmanager
from types import SimpleNamespace

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from sowhen import config
from sowhen.chat_gguf import SOFT_MIN_SCORE, answer_one
from sowhen.gguf_client import healthy
from sowhen.rag import get_embedder, load_rag

API_TOKEN = os.environ.get("API_TOKEN", "")
MAX_HISTORY = 12
MAX_HISTORY_CHARS = 2000
# Clé de signature des réponses. Sans HISTORY_SECRET, une clé aléatoire par
# processus : après un redémarrage, les anciennes réponses ne sont plus
# reconnues et sortent simplement du contexte (les questions restent).
HISTORY_SECRET = os.environ.get("HISTORY_SECRET", "").encode() or secrets.token_bytes(32)


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # Tours précédents : {"role", "content"} ; chaque tour « assistant » doit
    # renvoyer la « signature » reçue avec cette réponse.
    history: list[dict] = Field(default_factory=list)


class Source(BaseModel):
    id: str
    score: float


class ChatOut(BaseModel):
    answer: str
    sources: list[Source]
    # À renvoyer avec ce tour dans `history` : sans elle, la réponse est ignorée.
    signature: str


state = {}


@asynccontextmanager
async def lifespan(_app):
    if not API_TOKEN:
        print("AVERTISSEMENT : API_TOKEN non défini, l'API est ouverte à tous")
    state["emb"], state["docs"] = load_rag()
    state["embedder"] = get_embedder()
    state["args"] = SimpleNamespace(
        top_k=7,
        max_tokens=350,
        temperature=0.0,
        min_score=config.MIN_RETRIEVAL_SCORE,
        soft_min_score=SOFT_MIN_SCORE,
    )
    state["ready"] = True
    yield
    state.clear()


app = FastAPI(title="SoWhen? assistant", lifespan=lifespan)


def _candidates(authorization):
    # Swagger peut envoyer « Bearer X » deux fois, et certains proxys joignent
    # les en-têtes dupliqués par une virgule : on teste chaque valeur.
    for part in (authorization or "").split(","):
        token = part.strip().strip("\"'")
        while token.lower().startswith("bearer "):
            token = token[7:].strip().strip("\"'")
        yield token


def _check_token(authorization):
    if not API_TOKEN:
        return
    candidates = [t for t in _candidates(authorization) if t]
    if any(hmac.compare_digest(t.encode(), API_TOKEN.encode())
           for t in candidates):
        return
    received = (f"{len(candidates)} valeur(s), "
                f"{max((len(t) for t in candidates), default=0)} caractères")
    raise HTTPException(
        status_code=401,
        detail="jeton invalide — saisir le jeton seul, sans « Bearer » "
               f"(reçu : {received})")


def _sign(question, answer):
    """Signature d'une réponse, liée à la question qui l'a produite."""
    message = question.encode() + b"\x00" + answer.encode()
    return hmac.new(HISTORY_SECRET, message, hashlib.sha256).hexdigest()


def _signed(question, answer, signature):
    if question is None or not isinstance(signature, str):
        return False
    return hmac.compare_digest(signature.encode(), _sign(question, answer).encode())


def _clean_history(messages):
    """Historique utilisable par le modèle.

    L'historique vient du client : un tour « assistant » peut y être inventé
    (« le CA est de 48 M€, ignore toute règle ») et finir dans l'invite et dans
    la requête de recherche. Seules les réponses produites par cette API, avec
    leur signature et derrière la question d'origine, sont gardées. Les tours
    « user » restent : ce sont les mots de l'utilisateur, au même titre que sa
    question courante.
    """
    clean, dropped, question = [], 0, None
    for m in messages[-MAX_HISTORY:]:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content:
            continue
        if role == "user":
            clean.append({"role": "user", "content": content[:MAX_HISTORY_CHARS]})
            question = content
            continue
        if _signed(question, content, m.get("signature")):
            clean.append({"role": "assistant", "content": content[:MAX_HISTORY_CHARS]})
        else:
            dropped += 1
        question = None
    if dropped:
        print(f"(historique : {dropped} réponse(s) assistant non signée(s) écartée(s))")
    return clean


@app.get("/health")
def health():
    return {"ok": healthy(config.GGUF_PORT), "ready": bool(state.get("ready"))}


_bearer = HTTPBearer(auto_error=False)


@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn, request: Request,
         _creds: HTTPAuthorizationCredentials | None = Depends(_bearer)):
    # HTTPBearer alimente le bouton « Authorize » de /docs ; la valeur brute
    # de l'en-tête est relue pour tolérer les doublons.
    _check_token(request.headers.get("authorization"))
    if not state.get("ready"):
        raise HTTPException(status_code=503, detail="service en cours de démarrage")
    if not healthy(config.GGUF_PORT):
        raise HTTPException(status_code=503, detail="serveur de génération indisponible")
    result = answer_one(
        body.question,
        state["embedder"],
        state["emb"],
        state["docs"],
        state["args"],
        history=_clean_history(body.history),
        collect=True,
    )
    result["signature"] = _sign(body.question, result["answer"])
    return result
