#!/usr/bin/env bash
set -e

if [ ! -d "Depth-Anything-3" ]; then
    git clone https://github.com/ByteDance-Seed/Depth-Anything-3
fi

pip install -r requirements.txt
