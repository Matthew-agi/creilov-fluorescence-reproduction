#!/usr/bin/env bash
cd "${CREILOV_ROOT:-$(dirname "$0")/../..}" || exit 1
date -u '+%F %T UTC'
cat status
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader | awk -F', ' '{printf "%s   GPU %s   VRAM %s / %s\n",$1,$2,$3,$4}'
if grep -q ' RUNNING reward$' status; then
python3 - <<'PY'
from pathlib import Path
import csv,json,statistics
run=Path(Path("active-run-dir").read_text().strip()) if Path("active-run-dir").exists() else Path("run")
log=run/"reward-epochs.jsonl"
if log.exists():
    import subprocess
    rs=[]
    for line in subprocess.check_output(["tail","-n","14",str(log)],text=True).splitlines():
        try: rs.append(json.loads(line))
        except ValueError: pass
    if rs:
        print(f"Reward ensemble | {rs[-1]['active']} active in group | {len(list((run/'MLP_Reward_Models').glob('*.ckpt')))}/100 complete")
        print("Per-member optimizer steps    Epoch    Median train MSE    Median val MSE")
        for r in [r for r in rs if r['epoch']%2==0 or r is rs[-1]][-6:]:
            print(f"{r['steps']:26,d} {r['epoch']:8,d} {statistics.median(r['train']):19.6f} {statistics.median(r['validation']):17.6f}")
    raise SystemExit
root=run/'logs/reward' 
dirs=sorted(root.glob('version_[0-9]*'),key=lambda p:int(p.name.split('_')[-1]))
if not dirs:
    print("Starting first reward model")
else:
    p=dirs[-1]; print(f"Reward model {int(p.name[8:])+1}/100   |   maximum 2,000 epochs per model")
    rows={}
    if (p/'metrics.csv').exists():
        with (p/'metrics.csv').open() as f:
            for r in csv.DictReader(f):
                try:
                    s=int(r['step'])+1; e=int(r['epoch'])+1
                    vals={k:float(r[k]) for k in ('train_loss','val_loss') if r.get(k)}
                except (ValueError,KeyError,TypeError): continue
                rows.setdefault((e,s),{}).update(vals)
    complete=[k for k,v in rows.items() if len(v)==2]
    if complete:
        print("Completed steps   Epoch     Train MSE       Val MSE")
        keys=[k for k in complete if k[0]%2==0][-6:]
        if complete[-1] not in keys: keys.append(complete[-1])
        for e,s in keys[-6:]:
            v=rows[e,s]; print(f"{s:15,d} {e:7,d} {v['train_loss']:13.6f} {v['val_loss']:13.6f}")
        print("Epoch averages. Rows every 110 optimizer steps, plus the latest complete epoch.")
    else: print("Waiting for the first complete epoch.")
PY
else
tail -c 2400 run.log | tr '\r' '\n' | tail -6 | cut -c 1-180
fi
