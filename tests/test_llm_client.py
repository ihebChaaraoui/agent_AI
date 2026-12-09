"""Appel au modèle (gguf_client.chat_completion) : LangChain ou HTTP, même requête
et même réponse. Aucun serveur : ChatOpenAI.invoke et post sont bouchonnés."""
import pytest

from sowhen import config
from sowhen import gguf_client as g

langchain_openai = pytest.importorskip("langchain_openai")
from langchain_core.messages import AIMessage  # noqa: E402

PAYLOAD = {"messages": [{"role": "system", "content": "S"},
                        {"role": "user", "content": "Q"}],
           "max_tokens": 300, "temperature": 0.0, "repeat_penalty": 1.2}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    g._CLIENTS.clear()
    monkeypatch.setattr(g, "_LANGCHAIN", None)
    yield
    g._CLIENTS.clear()


def _stub_invoke(monkeypatch, content="Réponse.", finish="stop"):
    seen = {}

    def invoke(self, messages, **kwargs):
        seen.update(self=self, messages=messages, kwargs=kwargs)
        return AIMessage(content=content, response_metadata={
            "finish_reason": finish, "model_name": "local",
            "token_usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}})

    monkeypatch.setattr(langchain_openai.ChatOpenAI, "invoke", invoke)
    monkeypatch.setattr(config, "LLM_BACKEND", "langchain")
    return seen


def test_langchain_sends_same_request(monkeypatch):
    seen = _stub_invoke(monkeypatch)
    g.chat_completion(dict(PAYLOAD), port=8091)
    llm = seen["self"]
    assert seen["messages"] == PAYLOAD["messages"]
    assert llm.temperature == 0.0 and llm.max_retries == 0
    assert llm.openai_api_base == "http://127.0.0.1:8091/v1"
    # max_tokens et repeat_penalty partent tels quels dans le corps JSON.
    assert seen["kwargs"]["extra_body"] == {"max_tokens": 300, "repeat_penalty": 1.2}
    payload = llm._get_request_payload(seen["messages"], **seen["kwargs"])
    assert "max_completion_tokens" not in payload
    assert payload["extra_body"] == {"max_tokens": 300, "repeat_penalty": 1.2}


def test_langchain_result_has_openai_shape(monkeypatch):
    _stub_invoke(monkeypatch, content="Coupée au milieu", finish="length")
    data = g.chat_completion(dict(PAYLOAD))
    assert data["choices"][0]["message"]["content"] == "Coupée au milieu"
    assert data["choices"][0]["finish_reason"] == "length"
    assert data["usage"]["completion_tokens"] == 3


def test_client_reused(monkeypatch):
    seen = _stub_invoke(monkeypatch)
    g.chat_completion(dict(PAYLOAD))
    first = seen["self"]
    g.chat_completion(dict(PAYLOAD, max_tokens=50))
    assert seen["self"] is first
    g.chat_completion(dict(PAYLOAD, temperature=0.3))
    assert seen["self"] is not first


def test_http_backend_uses_post(monkeypatch):
    calls = []
    monkeypatch.setattr(config, "LLM_BACKEND", "http")
    monkeypatch.setattr(g, "post", lambda port, path, payload, timeout=600:
                        calls.append((port, path, payload)) or {"choices": []})
    g.chat_completion(dict(PAYLOAD), port=8091)
    assert calls == [(8091, "/v1/chat/completions", PAYLOAD)]


def test_fallback_when_langchain_missing(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_langchain(name, *a, **k):
        if name.startswith("langchain_openai"):
            raise ImportError("absent")
        return real_import(name, *a, **k)

    calls = []
    monkeypatch.setattr(builtins, "__import__", no_langchain)
    monkeypatch.setattr(config, "LLM_BACKEND", "langchain")
    monkeypatch.setattr(g, "post", lambda port, path, payload, timeout=600:
                        calls.append(path) or {"choices": []})
    g.chat_completion(dict(PAYLOAD))
    assert calls == ["/v1/chat/completions"]


def test_chat_gguf_calls_go_through_chat_completion(monkeypatch):
    from sowhen import chat_gguf as c
    payloads = []

    def fake(payload, port=config.GGUF_PORT, timeout=600):
        payloads.append(payload)
        return {"choices": [{"message": {"content": "Bonjour."}, "finish_reason": "stop"}]}

    monkeypatch.setattr(c, "chat_completion", fake)
    monkeypatch.setattr(c, "_set_lora_scale", lambda scale: False)
    c.ask("Q ?", [{"id": "x", "cos": 0.7, "text": "T"}])
    c.ask_conversation("Merci")
    c._base_chat({"messages": [{"role": "user", "content": "x"}], "temperature": 0})
    assert [p["repeat_penalty"] for p in payloads[:2]] == [1.2, 1.15]
    assert len(payloads) == 3
