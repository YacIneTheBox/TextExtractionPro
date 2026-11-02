#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

# S'assurer qu'Ollama tourne en arrière-plan
if ! pgrep -x "ollama" > /dev/null; then
    echo "🚀 Démarrage du serveur local Ollama en arrière-plan..."
    nohup ollama serve > /dev/null 2>&1 &
    sleep 2
fi

if [ "$1" = "cli" ]; then
    shift
    exec .venv/bin/python cli.py "$@"
else
    echo "🌐 Lancement de l'interface Web TextExtractionPro (Streamlit)..."
    exec .venv/bin/streamlit run app.py --server.headless true
fi
