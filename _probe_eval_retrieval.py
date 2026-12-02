import json, os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, r"C:\Users\Hokag\Desktop\sowhen-local")
import sowhen_local as S

emb, docs = S.load_rag()
embedder = S.get_embedder()
P = r"C:\Users\Hokag\Desktop\sowhen-local\sowhen_eval.jsonl"
items = S.load_eval(P)
print(f"{len(items)} items | {len(docs)} chunks RAG")
ok = 0
for it in items:
    hits = S.retrieve(it["question"], embedder, emb, docs, top_k=4)
    got = [h["id"] for h in hits]
    it["retrieved_top4"] = [{"id": h["id"], "score": round(h["score"], 3)} for h in hits]
    exp = it.get("expected_sources") or []
    hit = [e for e in exp if e in got]
    if exp:
        ok += 1 if hit else 0
        flag = "OK " if hit else "RAG-MISS"
    else:
        flag = "no-ref"
    print(f"{it['id']:4s} {flag:8s} top1={hits[0]['score']:.3f} {got}")
with open(P, "w", encoding="utf-8") as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
n_ref = sum(1 for it in items if it.get("expected_sources"))
print(f"\nRappel RAG : {ok}/{n_ref} questions avec au moins une source attendue dans le top-4")
print("retrieved_top4 enregistré dans sowhen_eval.jsonl")
