#!/usr/bin/env bash
# Install the PiArt CLI (plus VamsCLI and the sensor-only evaluator it wraps) into this repo's
# .venv from the event site. Re-run any time; it upgrades in place.
#   bash scripts/install_piart.sh            then:  uv run piart --help
set -euo pipefail
cd "$(dirname "$0")/.."
SITE="${PIART_SITE:-https://d27t2uy3cz642x.cloudfront.net}"
[ -d .venv ] || uv sync
uv pip install --python .venv --upgrade \
  "$SITE/hackathon/vamscli-2.7.0-py3-none-any.whl" \
  "$SITE/hackathon/hackathon_eval-0.1.0-py3-none-any.whl" \
  "$SITE/hackathon/piart-0.3.0-py3-none-any.whl"
.venv/bin/piart --version 2>/dev/null || .venv/Scripts/piart --version
