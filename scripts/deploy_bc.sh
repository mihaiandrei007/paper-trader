#!/bin/bash
# Deploy behavior-cloning pipeline to the Hetzner server and run end-to-end.
#
# Prerequisites:
#   - Hetzner server already set up with Python env at /root/venv
#   - Data uploaded to /root/paper-trader/data/
#   - scripts/bc_pipeline.py in the repo
#
# Usage:
#   bash scripts/deploy_bc.sh SERVER_IP
#   Example: bash scripts/deploy_bc.sh 46.62.246.199

set -euo pipefail

SERVER_IP=${1:-46.62.246.199}
SSH_CMD="ssh root@${SERVER_IP}"
REMOTE_ROOT="/root/paper-trader"

echo "[deploy] Target server: ${SERVER_IP}"
echo "[deploy] Uploading updated code..."

# Upload changed files
scp scripts/bc_pipeline.py            root@${SERVER_IP}:${REMOTE_ROOT}/scripts/
scp web/app.py                        root@${SERVER_IP}:${REMOTE_ROOT}/web/
scp agents/sb3_agent.py               root@${SERVER_IP}:${REMOTE_ROOT}/agents/
scp agents/trading_env.py             root@${SERVER_IP}:${REMOTE_ROOT}/agents/

echo "[deploy] Code uploaded. Stopping server + any running training..."

$SSH_CMD << 'EOF'
set -e
# Stop any running PPO training
curl -s -X POST "http://127.0.0.1:5000/cmd" \
  -H "Content-Type: application/json" \
  -d '{"command":"sb3 stop"}' 2>/dev/null || true

# Give it a moment to stop
sleep 3

# Kill the Flask server
pkill -f "python web/app.py" || true
sleep 2

# Activate venv and run BC pipeline
cd /root/paper-trader
source /root/venv/bin/activate

echo "[remote] Running BC collect + train pipeline..."
python scripts/bc_pipeline.py all --episodes 120 --epochs 40

echo "[remote] Installing bc_init as starting checkpoint..."
# Backup any existing best_model
if [ -f data/training/sb3_model/best_model.zip ]; then
  mv data/training/sb3_model/best_model.zip \
     "data/training/sb3_model/best_model_pre_bc_$(date +%s).zip"
fi

cp data/training/sb3_model/bc_init.zip data/training/sb3_model/best_model.zip

echo "[remote] Starting Flask server..."
PPO_N_ENVS=6 nohup python web/app.py \
  > data/server.log 2>&1 &

sleep 4

echo "[remote] Checking server is up..."
curl -s "http://127.0.0.1:5000/train/status" | head -c 200
echo
echo "[remote] Done. Server is running."
echo "[remote] Trigger fine-tune training via: curl POST /cmd 'sb3 train 15000000'"
EOF

echo ""
echo "[deploy] Server ready. Open http://${SERVER_IP}:5000 to monitor."
echo "[deploy] To start fine-tuning, type in the browser command box:"
echo "[deploy]   sb3 train 15000000"
