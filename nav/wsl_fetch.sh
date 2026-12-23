#!/usr/bin/env bash
# Trial of MultINav-Bench with the Go2 (WSL Ubuntu). Fetches the two code repositories and the channel episodes
# into ~/multinav, outside this repository.
set -euo pipefail
B=$HOME/multinav
MOLMO_COMMIT=1320b266d2b47aaa81c5f7a419cb9d3474e6994d       # pinned by MultINav's pyproject
MULTINAV_COMMIT=0f63f7a0b665ebcf1d83a8d5c4bfa86b4142e364
mkdir -p "$B/src" "$B/data"
cd "$B/src"
if [ ! -d MultINav ]; then
  git init -q MultINav
  git -C MultINav remote add origin https://github.com/ZGCA-HMI-Lab/MultINav.git
  git -C MultINav fetch -q --depth 1 origin "$MULTINAV_COMMIT"
  git -C MultINav checkout -q FETCH_HEAD
fi
if [ ! -d molmospaces ]; then
  git init -q molmospaces
  git -C molmospaces remote add origin https://github.com/allenai/molmospaces.git
  git -C molmospaces fetch -q --depth 1 origin "$MOLMO_COMMIT"
  git -C molmospaces checkout -q FETCH_HEAD
fi
[ -s "$B/data/channel.json" ] || curl -sSfL -m 900 -o "$B/data/channel.json" \
  https://huggingface.co/datasets/Piqiuni/MultINav-Bench/resolve/main/v1.2/benchmark/channel.json
echo "MultINav   $(git -C MultINav rev-parse HEAD)"
echo "molmospaces $(git -C molmospaces rev-parse HEAD)"
ls -l "$B/data"
du -sh "$B/src"/*
