#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
repo="$root/.tools/CombFold"
rev=f16de0376075df310f20fe75ef4fb64b4422e55b
if [[ ! -d "$repo/.git" ]]; then
    git init "$repo"
    git -C "$repo" fetch --depth 1 https://github.com/dina-lab3D/CombFold.git "$rev"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$repo" rev-parse HEAD)" == "$rev" ]]
git -C "$repo" diff --quiet HEAD --
make -C "$repo/CombinatorialAssembler" -j2 BOOST_INCLUDE=/usr/include BOOST_LIB=/usr/lib
