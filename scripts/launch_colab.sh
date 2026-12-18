#!/usr/bin/env bash
# Launch or resume GPT-2 pre-training on Google Colab from your Mac terminal,
# storing data and checkpoints directly on Google Drive.
#
# Usage:
#   ./scripts/launch_colab.sh [--gpu auto|A100|L4|T4] [--session llm-gpt2] [--stop-after]

set -euo pipefail

GPU="auto"
SESSION="llm-gpt2"
STOP_AFTER="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      GPU="$2"
      shift 2
      ;;
    --session|-s)
      SESSION="$2"
      shift 2
      ;;
    --stop-after)
      STOP_AFTER="true"
      shift
      ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"
if [[ ! -x "$COLAB_BIN" ]]; then
  echo "Error: colab CLI not found. Install with: uv tool install google-colab-cli" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_SCRIPT="$SCRIPT_DIR/colab_remote_train.py"

# 1. Reuse existing session or allocate a new GPU VM (A100 -> L4 -> T4).
if "$COLAB_BIN" status -s "$SESSION" >/dev/null 2>&1; then
  echo "[launch] Reusing active Colab session '$SESSION'."
else
  if [[ "$GPU" == "auto" ]]; then
    ALLOCATED=""
    for candidate in A100 L4 T4; do
      echo "[launch] Trying to allocate GPU: $candidate..."
      if "$COLAB_BIN" new -s "$SESSION" --gpu "$candidate"; then
        ALLOCATED="$candidate"
        echo "[launch] Allocated $candidate on session '$SESSION'."
        break
      fi
      echo "[launch] $candidate unavailable, trying next GPU..."
    done
    if [[ -z "$ALLOCATED" ]]; then
      echo "Error: Could not allocate A100, L4, or T4 on Colab." >&2
      exit 1
    fi
  else
    echo "[launch] Allocating GPU $GPU on session '$SESSION'..."
    "$COLAB_BIN" new -s "$SESSION" --gpu "$GPU"
  fi
fi

# 2. Mount Google Drive if not already mounted on this session.
if ! echo "import os, sys; sys.exit(0 if os.path.isdir('/content/drive/MyDrive') else 1)" | "$COLAB_BIN" exec -s "$SESSION" >/dev/null 2>&1; then
  echo "[launch] Mounting Google Drive at /content/drive..."
  "$COLAB_BIN" drivemount -s "$SESSION"
else
  echo "[launch] Google Drive already mounted at /content/drive."
fi

# 3. Execute the remote training script with --timeout 0 (no idle timeout) and stream logs live.
echo "[launch] Starting remote training (Ctrl+C detaches without deleting checkpoints on Drive)..."
"$COLAB_BIN" exec -s "$SESSION" --timeout 0 -f "$REMOTE_SCRIPT"

if [[ "$STOP_AFTER" == "true" ]]; then
  echo "[launch] Stopping session '$SESSION' to save compute units..."
  "$COLAB_BIN" stop -s "$SESSION"
else
  echo "[launch] Done. Remember to stop the VM when finished:"
  echo "  $COLAB_BIN stop -s $SESSION"
fi
