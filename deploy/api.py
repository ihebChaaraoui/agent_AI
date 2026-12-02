# -*- coding: utf-8 -*-
"""API HTTP du RAG + LoRA SoWhen? (wrapper FastAPI autour de answer_one).

Le serveur llama.cpp reste interne (GGUF_HOST=llama) ; l'embedder et l'index
RAG sont chargés une seule fois au démarrage.
"""

import hmac
import os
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


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[dict] = Field(default_factory=list)


class Source(BaseModel):
    id: str
    score: float


class ChatOut(BaseModel):
    answer: str
    sources: list[Source]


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


def _clean_history(messages):
    clean = []
    for m in messages[-MAX_HISTORY:]:
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content:
            clean.append({"role": role, "content": content[:MAX_HISTORY_CHARS]})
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
    return answer_one(
        body.question,
        state["embedder"],
        state["emb"],
        state["docs"],
        state["args"],
        history=_clean_history(body.history),
        collect=True,
    )
