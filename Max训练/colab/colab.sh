#!/usr/bin/env bash
# Colab CLI wrapper for WSL: keep the sign-in token in a local file (~/.local/share/python_keyring)
# because WSL has no running desktop keyring. Usage: ./colab/colab.sh <colab arguments>
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
exec "$HOME/.local/bin/colab" "$@"
