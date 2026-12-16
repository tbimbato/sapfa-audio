#!/bin/sh
# Double-click on macOS (or run from a terminal): opens the SAPFA menu.
# uv fetches Python and the libraries on the first run.
cd "$(dirname "$0")" || exit 1
PATH="$HOME/.local/bin:$PATH"  # where the uv installer puts it
if ! command -v uv >/dev/null; then
    echo "uv not found. Install it with:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo "then open sapfa.command again. Press Enter to close."
    read -r _
    exit 1
fi
exec uv run sapfa.py "$@"
