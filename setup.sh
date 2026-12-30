#!/bin/zsh
# Bootstrap on Apple Silicon. Keep upstream models and software separate from this repo.
set -euo pipefail
cd "${0:A:h}"
command -v uv >/dev/null || { echo 'Install uv first (brew install uv).'; exit 1; }
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12; fi
uv pip install --python .venv/bin/python --only-binary=:all: -r requirements-mac.txt
uv pip install --python .venv/bin/python --no-deps -e .
rev=4a611fdd5a1fe1f1a2d8d29bc0f31a300db659f5
if [[ ! -e sim ]]; then
  git clone --no-checkout https://github.com/ZhiyaoWen999/intact-zero-5kb.git sim
  git -C sim checkout --detach "$rev"
fi
if [[ "$(git -C sim rev-parse HEAD)" != "$rev" ]]; then
  echo "Expected sim at $rev. Left the existing checkout untouched."
  exit 1
fi
mkdir -p assets output
if [[ ! -f sim/piper/piper.xml ]]; then
  .venv/bin/python -m zipfile -e sim/piper.zip sim
fi
for t in jepa tracking cube marker; do
  if [[ ! -f "sim/$t.xml" ]]; then .venv/bin/python sim/build.py "$t"; fi
done
if [[ "${1:-}" != --no-luna && ! -f sim/airpods.xml ]]; then
  if [[ ! -e assets/luna.rar ]]; then
    curl -fL --retry 2 -o assets/luna.rar.part 'https://drive.usercontent.google.com/download?id=1O-KZ_nv5eilIdw5XLhxaK69tu2DX7ET1&export=download&confirm=t'
    mv assets/luna.rar.part assets/luna.rar
  fi
  echo 'be5cf83a1fa9c7ae526411aa0f765c797ca7b2bde1c0b7a9fcaf6ee805ec0673  assets/luna.rar' | shasum -a 256 -c -
  if [[ ! -f sim/luna/links.json ]]; then
    src="$(mktemp -d -t trinkle-luna)"
    trap 'rm -rf -- "$src"' EXIT
    bsdtar -xf assets/luna.rar -C "$src"
    (cd sim && ../.venv/bin/python convert_luna.py "$src")
  fi
  .venv/bin/python sim/build.py airpods
fi
zsh studio/build.sh
uv pip check --python .venv/bin/python
echo 'Ready. Try ./run.sh penspin --show'
