#!/usr/bin/env bash

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
    echo ">> Creating .venv ..."
    python3 -m venv .venv
fi

source .venv/bin/activate
