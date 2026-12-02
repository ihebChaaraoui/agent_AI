
PY="C:/Users/TAKOS-Dev/.unsloth/studio/unsloth_studio/Scripts/python.exe"

# lister / filtrer
"$PY" rag_admin.py list
"$PY" rag_admin.py list --grep tech_ --full

# ajouter (contenu direct ou fichier UTF-8)
"$PY" rag_admin.py add --id techno_x_note --question "C'est quoi X chez SoWhen ?" \
      --content "Texte de la réponse…"
"$PY" rag_admin.py add --id techno_y_note --question "…" --content-file fiche.txt

# modifier une fiche existante
"$PY" rag_admin.py edit --id tech_ia_note --content-file nouvelle_ia.txt
"$PY" rag_admin.py edit --id tech_ia_note --question "C'est quoi l'IA ?"

# vérifier l'intégrité (et tester une requête)
"$PY" rag_admin.py check
"$PY" rag_admin.py check --query "C'est quoi l'IoT ?" --top-k 5