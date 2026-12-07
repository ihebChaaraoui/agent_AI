#!/usr/bin/env bash
# Entraînement de l'adaptateur v6 :
#   jeu de données -> contrôle CPU -> essai à blanc -> entraînement -> export GGUF.
# Usage : ./train-v6.sh          (réglages choisis selon la VRAM : moins de 11 Go -> 8gb)
#         ./train-v6.sh 8gb      (préréglage 8 Go : seq 2048, r 8) ; full : réglages complets
#         ./train-v6.sh check    (jeu de données + contrôle CPU seulement)
#         ./train-v6.sh nobuild  (garde data/sft/train.jsonl tel quel)
# Python : variable PYTHON, sinon python3 (environnement avec unsloth). Voir docs/entrainement-v6.md.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
PY="${PYTHON:-python3}"
MODE=auto; CHECK=0; NOBUILD=0
for a in "$@"; do
  case "$a" in
    8gb) MODE=8gb ;; full) MODE=full ;; check) CHECK=1 ;; nobuild) NOBUILD=1 ;;
  esac
done
PRESET=()
if [[ "$MODE" == 8gb ]]; then
  PRESET=(--preset 8gb)
elif [[ "$MODE" == auto ]] && command -v nvidia-smi >/dev/null; then
  VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
  echo "GPU : ${VRAM} Mo"
  (( VRAM < 11000 )) && PRESET=(--preset 8gb)
fi
echo "Réglages : ${PRESET[*]:-complets, seq 3072, r 16}"

if (( NOBUILD )); then
  echo "=== 0/4 Jeu de données gardé tel quel : data/sft/train.jsonl"
else
  echo "=== 0/4 Assemblage du jeu de données"
  "$PY" -m sowhen.sft.build
fi

echo "=== 1/4 Contrôle du masque des labels (CPU)"
"$PY" -m sowhen.cli train "${PRESET[@]}" --check-only
if (( CHECK )); then echo "Contrôle terminé. Relancer sans « check » pour entraîner."; exit 0; fi

echo "=== 2/4 Essai à blanc (2 pas, pic de VRAM, sauvegarde, export)"
"$PY" -m sowhen.cli train "${PRESET[@]}" --online --max-steps 2 --out runs/smoke-adapter
"$PY" -m sowhen.cli export-gguf --online --adapter runs/smoke-adapter --out runs/smoke-adapter.gguf

echo "=== 3/4 Entraînement"
"$PY" -m sowhen.cli train "${PRESET[@]}" --online

echo "=== 4/4 Export GGUF"
"$PY" -m sowhen.cli export-gguf --online

cat <<EOT

Terminé : sowhen-gguf/sowhen-lora-adapter-v6.gguf
Copier ce fichier dans sowhen-gguf/ de la machine de service, puis :
  SOWHEN_LORA=sowhen-lora-adapter-v6.gguf (start-llm.bat, ou LORA_FILE dans .env pour Docker)
  python -m sowhen.evaluate run --file data/sft/eval_questions.jsonl --tag v6 --ja-arm both
EOT
