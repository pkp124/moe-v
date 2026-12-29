#!/bin/sh
# Builds the gem5 that the firmware tests run on, at a fixed version:
#
#   tools/build_gem5.sh <directory>    leaves <directory>/gem5.opt
#
# Takes about an hour on 4 cores. If it is interrupted, run it again to carry on.
# CI keeps the result until this file changes. Needs, on Ubuntu 24.04:
#   build-essential git lld m4 scons python3-dev zlib1g-dev libgoogle-perftools-dev
set -eu

commit=253fdb826cb6fbdffadb59d4e30994d831e18e9f # version 26.0
directory=${1:?usage: $0 <directory>}

mkdir -p "$directory/source"
cd "$directory/source"
if [ "$(git rev-parse --verify -q HEAD 2>/dev/null)" != "$commit" ]; then
  git init -q
  git fetch -q --depth 1 https://github.com/gem5/gem5.git "$commit"
  git checkout -q --force FETCH_HEAD # an interrupted checkout leaves files
fi

# Without Ruby, a detailed cache model that the systems here don't use.
scons defconfig build/RISCV build_opts/RISCV
scons setconfig build/RISCV RUBY=n
scons build/RISCV/gem5.opt -j"$(nproc)" --linker=lld --ignore-style

# Debug information makes the program about 20 times larger.
strip -o ../gem5.opt build/RISCV/gem5.opt
