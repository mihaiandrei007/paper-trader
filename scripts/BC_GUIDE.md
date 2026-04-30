# Behavior Cloning + PPO Fine-Tuning — Step-by-Step Guide

This guide walks through warm-starting your PPO model from the GA classical agent,
then fine-tuning with reinforcement learning. Based on deep research (Jump-Start RL,
DAPG, AWAC) this gives roughly 2-10x sample efficiency over training PPO from scratch.

## The Pipeline

1. **Collect** — run the GA agent through ~120 episodes, record (obs, action, return)
2. **Train BC** — fresh PPO network, train on demos with MSE loss on actions + values
3. **Install** — copy `bc_init.zip` as the starting checkpoint
4. **Fine-tune** — standard PPO training with the BC model as starting point

## Quick Start (Automated)

From your laptop PowerShell (with ssh + scp available):

```bash
bash scripts/deploy_bc.sh 46.62.246.199
```

This does everything end-to-end on the server: uploads code, stops training, runs the BC pipeline (~15 min), installs the BC-init checkpoint, restarts the server.

Then in the browser at `http://46.62.246.199:5000`, type:
```
sb3 train 15000000
```

## Manual Steps (if you want to see what's happening)

### Step 1 — Stop current training (in browser)
```
sb3 stop
```

### Step 2 — Upload code (PowerShell on laptop)
```
scp scripts/bc_pipeline.py      root@46.62.246.199:/root/paper-trader/scripts/
scp web/app.py                  root@46.62.246.199:/root/paper-trader/web/
scp agents/sb3_agent.py         root@46.62.246.199:/root/paper-trader/agents/
scp agents/trading_env.py       root@46.62.246.199:/root/paper-trader/agents/
```

### Step 3 — Run BC pipeline on server (in PuTTY)
```
cd /root/paper-trader
source /root/venv/bin/activate
python scripts/bc_pipeline.py all --episodes 120 --epochs 40
```

Expected output:
```
[bc] universe: 40 symbols
[bc] loaded scaler from ...
[bc] ep 10/120  demos so far:   2400  elapsed: 9.1s
...
[bc] saved 24000 demonstrations to data/training/bc_demonstrations.npz
[bc]   obs shape: (24000, 247)
[bc]   action shape: (24000, 40)
[bc]   action stats: min=-1.000 max=1.000 mean=0.012 nonzero_frac=0.241
...
[bc] epoch  1/40  train pi=0.08  vf=1.23  val pi=0.09  vf=1.15  corr=+0.72 nonzero=0.31
[bc] epoch 10/40  train pi=0.03  vf=0.45  val pi=0.03  vf=0.41  corr=+0.88 nonzero=0.42
...
[bc] saved BC-initialized model to data/training/sb3_model/bc_init.zip
```

### Step 4 — Install BC model as starting checkpoint

In the browser command box:
```
sb3 bc_status
```
Should show `bc_init.zip: yes`

Then:
```
sb3 bc_init
```

Output: `BC-initialized model installed as checkpoint.`

### Step 5 — Restart server to pick up fresh state (PuTTY)
```
pkill -f "python web/app.py"
cd /root/paper-trader
source /root/venv/bin/activate
PPO_N_ENVS=6 nohup python web/app.py > data/server.log 2>&1 &
```

### Step 6 — Start fine-tuning (browser)
```
sb3 train 15000000
```

## What to Watch

### Good signs (BC worked)
- Initial reward around **-0.2 to -0.5** on first checkpoint (NOT -3.0 from scratch)
- `val pi` during BC training was **< 0.05**
- `corr` score was **> 0.85** (BC actions match GA actions)
- After 100k steps of fine-tuning: reward stabilizes
- After 500k steps: reward passes GA baseline (which was around -0.2 to 0)
- After 2M steps: reward in positive territory

### Warning signs (catastrophic forgetting)
- Reward drops below **-2** in first 50k steps → policy collapsed
- `approx_kl > 0.05` consistently → updates too aggressive
- Reward plateau at -0.5 for 1M+ steps → BC was too biased

### Abort criteria
- No improvement above BC starting point after **500k steps** → revert to regular PPO
- Reward trending down monotonically for **200k steps** → stop and investigate

## Expected Timeline (at 6 parallel envs, ~300 steps/sec)

| Phase | Duration |
|-------|----------|
| Demo collection | 2-5 minutes |
| BC training | 5-15 minutes |
| Fine-tune 500k steps | ~30 minutes |
| Fine-tune 2M steps | ~2 hours |
| Fine-tune 15M steps | ~15 hours |

## Fallback: If BC Fails

If after 1M fine-tune steps the reward is worse than -0.5:

```
sb3 stop
```

In PuTTY, revert to the backup (it was named `best_model_pre_bc_*.zip`):
```
cd /root/paper-trader/data/training/sb3_model/
ls -la
# copy the most recent pre_bc backup back to best_model.zip
cp best_model_pre_bc_<timestamp>.zip best_model.zip
```

Then in browser:
```
sb3 train 10000000
```

This resumes the pre-BC checkpoint and continues regular PPO training.

## Research References

- Uchendu et al. 2023 "Jump-Start Reinforcement Learning" — core BC+PPO recipe
- Rajeswaran et al. 2018 "DAPG" (Demo-Augmented Policy Gradient) — MuJoCo results
- Nair et al. 2020 "AWAC" — offline-to-online fine-tuning
- Ross & Bagnell 2010 "DAgger" — BC error compounding
