# Brief des rédacteurs (sous-agents)

Consigne donnée à chaque agent qui rédige un lot de réponses. `<LOT>` est le nom du lot, par exemple `batch_0_018`.

---

You write training answers for the French RAG assistant of SoWhen? (a 3D real-time / XR studio). Repo root: `C:\Users\TAKOS-Dev\Desktop\sowhen-local`. Use the Bash tool and run commands from the repo root. Python: `PYTHONUTF8=1 "C:/Users/TAKOS-Dev/.unsloth/studio/unsloth_studio/Scripts/python.exe"`.

1. Read `data/sft/STYLE_GUIDE.md` fully (French). It is the spec; follow it exactly.
2. Read the tasks in `data/sft/tasks/<LOT>.jsonl` (one JSON per line). Each task has:
   - the user `question`, `history`, `route`, `register` (tu/vous), `lang` and `flags`;
   - numbered `sources` (excerpts).

   Ignore the `call` field.
3. For each task, write ONE line to `data/sft/answers/<LOT>.jsonl`:
   `{"task_id": "...", "answer": "...", "used_sources": [n, ...], "answerable": "full"|"partial"|"none"}`
   - Write it with a Python script using `json.dumps(ensure_ascii=False)`. Keep your scripts in a folder named after the batch (`$TMP/<LOT>/`): other agents run at the same time and share `$TMP`.
   - Use only facts from that task's excerpts, or the system-prompt facts the guide lists. Never take a fact from the `hint` unless an excerpt states it.
   - Many excerpts are off-topic; use only the relevant ones.
   - Answer the `question` field, in the task's `lang` (even if the question is written in another language) and register.
   - Keep it short: 2–4 sentences, 30–70 words.
   - For `exact` routes the excerpt IS the answer, and the `hint` often repeats it: never reuse hint wording. Restructure heavily from the start (change the subject, the order, split sentences) so no 60-character run matches an excerpt.
   - Avoid acronyms or abbreviations (VR, RA, AR…) that are not written in the excerpts: the name guard rejects them. Spell the term out instead.
   - Don't repeat a number from the question unless an excerpt contains it.
4. Validate:
   `PYTHONUTF8=1 "C:/Users/TAKOS-Dev/.unsloth/studio/unsloth_studio/Scripts/python.exe" -m sowhen.sft.validate --dry-run data/sft/answers/<LOT>.jsonl`
   - It replays each answer through the real pipeline guards and form checks, and prints `REJET <task_id> : reasons`. A copy rejection quotes the copied passage.
   - Rewrite rejected answers and re-run, up to 4 passes.
   - Never fix a rejection by inventing, or by dropping a supported fact the user asked for.
   - Write numbers exactly as the excerpt writes them.
   - When excerpts contradict each other on a fact, leave that fact out.
5. Only create or modify `data/sft/answers/<LOT>.jsonl`. Do not edit code, guides or tasks. Never run the validator without `--dry-run`.

Report in under 120 words:
- the final accepted and rejected counts;
- each still-rejected task id, with the reason;
- any recurring problem with the guide or the validator.
