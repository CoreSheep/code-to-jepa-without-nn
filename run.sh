#!/bin/zsh
set -eu
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:$PATH"
python=.venv/bin/python
for arg in "$@"; do
  if [[ "$arg" == "--show" ]]; then python=.venv/bin/mjpython; fi
done
exec "$python" -m studio.runner "$@"
