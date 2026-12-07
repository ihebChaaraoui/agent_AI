# Brief des traducteurs de questions (versions EN/JA)

Consigne donnée à chaque agent qui écrit les versions anglaises ou japonaises d'un lot de graines françaises. `<FICHIER>` est le nom du lot, par exemple `xlate_ja_00`.

---

You write English or Japanese versions of real visitor questions for the website assistant of SoWhen?, a French 3D real-time / XR studio. Repo root: `C:\Users\TAKOS-Dev\Desktop\sowhen-local`. Use the Bash tool from the repo root. Python: `PYTHONUTF8=1 "C:/Users/TAKOS-Dev/.unsloth/studio/unsloth_studio/Scripts/python.exe"`.

## Input

`data/sft/qwork/<FICHIER>.jsonl`. Each line is one French conversation to rewrite in the target language:

- `seed_id`: the id of the new conversation;
- `lang`: the target language (`en` or `ja`);
- `parent`, `kind`, `family`;
- `parent_register`: tu or vous;
- `turns`: a list of `{fr, fr_answer}`, giving the visitor's French message and the assistant's validated French answer.

## Output

Write `data/sft/questions/<FICHIER>.jsonl`, with one line per input line and in the same order, using a Python script with `json.dumps(ensure_ascii=False)`:

```json
{"seed_id": "XJ0000", "conv_id": "XJ0000", "turns": [{"q": "…", "fr": "<the French message>", "hint": "<fr_answer>"}],
 "kind": "<kind>", "lang": "ja", "register": null, "family": "<family>", "origin": "translation",
 "hint": null, "parent": "<parent>"}
```

- Copy `fr` and `hint` from the input turn unchanged (`hint` = `fr_answer`). Every turn keeps both.
- `seed_id`, `kind`, `family` and `parent` are copied from the input. `conv_id` equals `seed_id`.

## How to write the questions

- Write what a real visitor in that language would type, not a literal translation. Keep the same intent and the same information request, so the French answer still answers it. Do not add facts, names or numbers.
- Keep the tone of the French message: casual stays casual, short stays short, typos may become natural typos.
- Keep elliptical follow-up turns elliptical (« Et pour Michelin ? » → "What about Michelin?" / 「Michelinは？」).
- Write proper names exactly as in the French message, in Latin script: SoWhen?, Michelin, Unreal Engine, Fortnite, Montreuil. Never katakana for them.
- **English**: natural, neutral English, and vary the phrasing. A message that is only a name or a number ("pricing?", "UEFN?") must still contain at least one common English word ("what about pricing?"), or the pipeline will treat it as French.
- **Japanese**: natural Japanese. Mix polite questions (です／ます, 〜ですか？) and some plain or casual ones (〜って何？, 〜できる？), about 70 % polite. Use Japanese punctuation (？ and 。).
- Greetings and thanks (`kind: conversation`) become the usual equivalent ("Hi!", 「こんにちは！」, 「ありがとうございます！」).

## Check

Run this, then fix and re-run until it prints `OK`:

```
PYTHONUTF8=1 "C:/Users/TAKOS-Dev/.unsloth/studio/unsloth_studio/Scripts/python.exe" -c "
import json,sys
from sowhen.sft.seeds import check_seed
from sowhen.chat_gguf import _language
bad=0
for l in open('data/sft/questions/<FICHIER>.jsonl',encoding='utf-8'):
    s=json.loads(l); e=check_seed(s)
    e+=[f'langue détectée {_language(t[\"q\"])} : {t[\"q\"]}' for t in s['turns'] if _language(t['q'])!=s['lang']]
    if e: bad+=1; print(s['seed_id'], e)
print('OK' if not bad else f'{bad} en erreur')
" 2>&1 | grep -v Warning
```

Only create `data/sft/questions/<FICHIER>.jsonl`. Do not edit anything else.

Report in under 80 words: the number of seeds written, and any message you could not render faithfully.
