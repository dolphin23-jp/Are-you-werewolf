#!/bin/sh
set -eu
unset OPENAI_API_KEY ANTHROPIC_API_KEY
export PYTHONPATH=../.. PYTHONHASHSEED=0
python track.py > track.log
python compare_memory.py
python check_memory.py
