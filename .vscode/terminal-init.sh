#!/usr/bin/env bash
# Load standard user bashrc if readable
if [ -r "$HOME/.bashrc" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.bashrc"
fi

# Auto-activate project virtual environment
if [ -f "/home/pce118/Desktop/pickleball-vision-ai-main/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "/home/pce118/Desktop/pickleball-vision-ai-main/.venv/bin/activate"
fi
