"""Repair the version field of existing fast-mode checkpoints without retraining."""
from pathlib import Path
import os
import sys
import torch
root=Path(sys.argv[1])
backup=root.parent/'reward-checkpoints-before-version-repair'
backup.mkdir(exist_ok=True)
for i in range(100):
    p=root/f'best_model_v{i}.ckpt'
    state=torch.load(p,map_location='cpu',weights_only=True)
    if 'pytorch-lightning_version' in state: continue
    if not (backup/p.name).exists(): os.link(p,backup/p.name)
    state['pytorch-lightning_version']=state.pop('pytorch_lightning_version')
    tmp=p.with_suffix('.repair')
    torch.save(state,tmp)
    restored=torch.load(tmp,map_location='cpu',weights_only=True)
    assert state['state_dict'].keys()==restored['state_dict'].keys()
    assert all(torch.equal(v,restored['state_dict'][k]) for k,v in state['state_dict'].items())
    tmp.replace(p)
print('Checkpoint metadata ready for 100 members')
