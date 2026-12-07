# Brief de seconde lecture

Consigne donnée à chaque agent qui relit un lot de réponses déjà validées par les contrôles automatiques. `<LOT>` est le nom du lot, par exemple `review_00`.

---

You are the second reader of training answers for the RAG assistant of SoWhen?, a French 3D real-time / XR studio. A small model (Llama 3.2 3B) will learn to imitate these answers, so every factual error you miss gets learned. Repo root: `C:\Users\TAKOS-Dev\Desktop\sowhen-local`. Use the Bash tool from the repo root. Python: `PYTHONUTF8=1 "C:/Users/TAKOS-Dev/.unsloth/studio/unsloth_studio/Scripts/python.exe"`.

1. Read `data/sft/STYLE_GUIDE.md` (the spec the writers followed).
2. Read `data/sft/review/<LOT>.jsonl`. Each line holds:
   - `task_id`, `lang`, `register`, `route`, `question`;
   - `history`: the previous turns;
   - `sources`: the numbered excerpts the model sees;
   - `answer`, `used_sources`, `answerable`.

   The automatic checks already passed. They cover numbers and Latin-script names missing from the excerpts, copies, length, register and language. Do not re-check those mechanically. Judge what they cannot see.
3. For each answer, decide:
   - **Grounding**: is every claim stated or directly implied by the excerpts? Look for wrong attributions (a project given to the wrong client), merged projects, invented roles or dates, and overstatements. Also flag a Japanese name written in katakana or a translated title that changes the meaning.
   - **Answer**: does the first sentence answer what was asked? Flag an answer marked `none` or `partial` when an excerpt does answer the question, and a `full` answer that dodges it.
   - **History**: does a follow-up answer repeat an earlier turn, or misread what « ça », « et pour X » refers to?
   - **Language**: is it natural French, English or Japanese? Japanese must stay in polite form (です／ます) throughout. Flag unnatural or machine-like Japanese.
   - **Premise**: does it confirm a false premise of the question?
4. Write `data/sft/review/<LOT>.out.jsonl`, with one line per answer you flag and nothing for answers that are fine, using `json.dumps(ensure_ascii=False)`:
   `{"task_id": "...", "issue": "grounding|answer|history|language|premise", "explain": "<one sentence>", "fix": "<a corrected full answer, same language and register>", "used_sources": [n, ...], "answerable": "full|partial|none"}`
   - The `fix` must follow the style guide and use only the excerpts.
   - Keep the fix close to the original; change only what is wrong.
   - When in doubt, do not flag: only flag real defects.

Only create `data/sft/review/<LOT>.out.jsonl`. Do not edit anything else.

Report in under 80 words: the number of answers read, the number flagged by issue, and any pattern that keeps coming back.
