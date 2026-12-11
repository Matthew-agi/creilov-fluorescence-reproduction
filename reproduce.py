"""Single-parent CreiLOV reproduction. See README.md for stage ordering."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import subprocess
import sys
import tarfile
import urllib.request

HERE = Path(__file__).resolve().parent
REV = 'ccf68ae56917f5794deadd5d91b1074924d43703'
ARCHIVE_SHA = '359d04d5f0623d1764d45f1c0138ead5c19c2af57dc63cbb213dc9832fc0e6e6'
BASE_REV = '08e4846e537177426273712802403f7ba8261b6c'
ALIGNED_REV = '146b8b5b739719e1a0e9986eaff88a70c3b8cd67'
MODEL = 'esm2_t33_650M_UR50D'
WT = 'MAGLRHTFVVADATLPDCPLVYASEGFYAMTGYGPDEVLGHNARFLQGEGTDPKEVQKIRDAIKKGEACSVRLLNYRKDGTPFWNLLTVTPIKTPDGRVSKFVGVQVDVTSKTEGKALA'
assert WT[42] == 'A'
NATURAL_CREILOV = WT[:42] + 'C' + WT[43:]
AA = 'ACDEFGHIKLMNPQRSTVWY'
def check(condition, message):
    if not condition:
        raise ValueError(message)

def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=str)+'\n')

def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def panel(frame):
    frame = frame.copy()
    for s in frame.Sequence:
        check(len(s)==len(WT) and set(s)<=set(AA) and sum(x!=y for x,y in zip(WT,s))==5, 'Invalid five-mutant')
    frame['Masked_Sequence']=[''.join(b if b==a else '<mask>' for a,b in zip(NATURAL_CREILOV,s)) for s in frame.Sequence]
    return frame

def prepare(args):
    import numpy as np
    import pandas as pd
    archive=args.archive or Path('archive.tar.gz')
    if not archive.exists():
        urllib.request.urlretrieve(f'https://raw.githubusercontent.com/RomeroLab/RLXF/{REV}/paper_analysis.tar.gz', archive)
    check(sha(archive)==ARCHIVE_SHA, 'Release archive checksum mismatch')
    with tarfile.open(archive) as tar:
        for m in tar:
            p=Path(m.name)
            if p.parts[:2]==('paper_analysis','CreiLOV') and m.isfile():
                check('..' not in p.parts,'Invalid path')
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('wb') as f: shutil.copyfileobj(tar.extractfile(m),f)
    d=Path('paper_analysis/CreiLOV')
    subprocess.run([sys.executable,str(HERE/'audit_release.py'),'.'],check=True,stdout=open('release-check.json','w'))
    df=pd.read_pickle(d/'ppo/CreiLOV_4cluster_df.pkl.gz')
    splits=pd.read_pickle(d/'ppo/CreiLOV_EnsMLP_splits_df.pkl')
    parts=[]
    for label,idx in zip(('train','validation','test'),splits):
        part=df.iloc[idx][['Sequence','log_mean']].copy()
        part['split']=label
        part['row']=idx
        part['distance']=[sum(x!=y for x,y in zip(WT,s,strict=True)) for s in part.Sequence]
        check(part.distance.value_counts().to_dict()==({0:2,1:2204,2:176,3:978,4:3565} if label=='train' else {5:len(idx)}),'Distance histogram mismatch')
        parts.append(part)
    combined=pd.concat(parts)
    check(np.isfinite(combined.log_mean).all(),'Invalid fluorescence')
    combined.to_parquet('splits.parquet',index=False)
    panel(pd.read_csv(d/'simulated_annealing/simulated_annealing_trials/unique_designs_from_100_SA_trials.csv')).to_parquet('archived-panel.parquet',index=False)
    # Stage only the code used by this reproduction. Archive stays untouched.
    code=Path('authors'); code.mkdir(exist_ok=True)
    files={'ppo/MLP.py','ppo/functions.py','ppo/PPO_with_psampling_and_model_saving.py',
           'ppo/dataloading_RLXF_ESM2.py','sft/SFT_ESM2_curated_data_from_SA.py',
           'reward_models/Training_MLP_Ensemble.py','simulated_annealing/SA_utils.py','simulated_annealing/Running_SA.py'}
    manifest={}
    for rel in sorted(files):
        src=d/rel
        out=code/src.name
        s=src.read_text().replace('from torchtext import vocab','import vocab_compat as vocab')
        if src.name=='MLP.py': s='\n'.join(l for l in s.splitlines() if not l.startswith('df = pd.read_pickle'))
        if src.name=='functions.py': s='\n'.join(l for l in s.splitlines() if not l.startswith(('from conv_vae_model import','from reward_model import')))
        if src.name=='functions.py':
            s=s.replace('MLP.load_from_checkpoint(checkpoint_path)','MLP.load_from_checkpoint(checkpoint_path, map_location="cpu")')
        if src.name=='Training_MLP_Ensemble.py':
            s=s.split('# In[7]:')[0]
            s='\n'.join(l for l in s.splitlines() if not l.startswith(('df = pd.read_pickle','df.head()')))
        if src.name=='Running_SA.py':
            # Only two helper imports are actually used from functions.py.
            s='\n'.join(('from functions import load_reward_model' if l.startswith('from functions import') else l) for l in s.splitlines())
        if src.name.startswith('SFT_ESM2'):
            s=s.replace('from_pretrained(f"facebook/{self.model_identifier}")',f'from_pretrained(f"facebook/{{self.model_identifier}}", revision="{BASE_REV}")')
        if args.fast:
            from fast_policy import stage_source
            s=stage_source(src.name,s)
        if src.name.startswith(('SFT_ESM2','PPO_with_')):
            s='import clipping_control\n'+s.replace('torch.nn.utils.clip_grad_norm_(', 'clipping_control.clip(self, ')
        out.write_text(s+'\n')
        manifest[rel]={'original':sha(src),'staged':sha(out)}
    save('manifest.json',dict(fast=bool(args.fast),revision=REV,archive=ARCHIVE_SHA,sources=manifest,base=BASE_REV,aligned=ALIGNED_REV,
        cross_split_duplicate_sequences=int((combined.groupby('Sequence').split.nunique()>1).sum())))
    assay(d)

def assay(d):
    import numpy as np
    import pandas as pd
    from python_calamine import CalamineWorkbook
    w=CalamineWorkbook.from_path(str(d/'experimental_data/experiment_data.xlsb'))
    def frame(name):
        r=w.get_sheet_by_name(name).to_python()
        return pd.DataFrame(r[1:],columns=r[0])
    f=frame('in_vivo_data')
    f=f[f.Model!=''].copy()
    rr=[]
    for _,r in f.iterrows():
        vals=[]
        for i in (1,2,3):
            v=float(r[f'normalized_score_rep{i}'])
            vals.append(v)
            rr.append(dict(id=r.ID,model=r.Model,plate=r.plate,replicate=i,normalized=v,fluorescence=r[f'F495_rep{i}'],od=r[f'OD600_rep_{i}']))
        check(np.isclose(np.mean(vals),float(r.Average),atol=1e-5),'Workbook replicate mean mismatch')
    reps=pd.DataFrame(rr)
    reps['ratio']=reps.fluorescence/reps.od
    for plate,g in reps.groupby('plate'):
        def control(name):
            v=g[g.model==name].set_index('replicate').ratio
            return v.mean() if plate==0 else g.replicate.map(v)
        empty,wt=control('Empty Plasmid'),control('WT')
        reps.loc[g.index,'recomputed']=(g.ratio-empty)/(wt-empty)
    check(np.allclose(reps.normalized,reps.recomputed,atol=1e-8),'Raw assay normalization mismatch')
    reps.to_csv('assay-replicates.csv',index=False)
    f[['ID','Model','plate','Num_of_mutations','Average','SD']].to_csv('assay-variants.csv',index=False)
    from scipy.stats import ttest_ind
    designs=f[f.Model.str.contains('ESM2|VAE',regex=True)].copy()
    designs['bin']=np.where(designs.Average<.69,'low',np.where(designs.Average>1,'above_wt','intermediate'))
    bins=designs.groupby(['Model','Num_of_mutations','bin']).size().unstack(fill_value=0)
    bins.to_csv('assay-bins.csv')
    tests=[]
    for family in ('ESM2','VAE'):
        for n,g in designs[designs.Model.str.contains(family)].groupby('Num_of_mutations'):
            a=g[g.Model.str.startswith('Aligned')].Average.astype(float)
            b=g[g.Model.str.startswith('Pretrained')].Average.astype(float)
            tests.append(dict(family=family,mutations=n,aligned_n=len(a),base_n=len(b),
                two_sided_equal_variance_p=ttest_ind(a,b,equal_var=True).pvalue))
    pd.DataFrame(tests).to_csv('assay-tests.csv',index=False)
    q=frame('in_vitro_for_plotting')
    check(np.allclose(q[['QY_rep_1','QY_rep_2','QY_rep_3']].astype(float).mean(axis=1),q.QY_average.astype(float)),'QY replicate mean mismatch')
    q.to_csv('quantum-yield.csv',index=False)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4))
    groups=f[f.Model.str.contains('ESM2|VAE',regex=True)].groupby(['Model','Num_of_mutations'])
    for j,((m,n),g) in enumerate(groups):
        ax.scatter([j]*len(g),g.Average,label=f'{m} {int(n)}')
    ax.axhline(1,color='gray'); ax.set_ylabel('Published fluorescence relative to WT')
    ax.set_xticks([]); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig('assay.png'); plt.close(fig)

def setup():
    a=Path('authors').resolve()
    check(a.is_dir(),'Run prepare first')
    sys.path.insert(0,str(a))
    import torch
    torch.set_num_threads(min(2,os.cpu_count() or 1))
    return torch

def ensemble():
    from MLP import MLP
    return [MLP.load_from_checkpoint(f'MLP_Reward_Models/best_model_v{i}.ckpt',map_location='cpu').eval().requires_grad_(False) for i in range(100)]

def reward(args):
    import pandas as pd
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping
    from pytorch_lightning.loggers import CSVLogger
    import Training_MLP_Ensemble as au
    d=Path('paper_analysis/CreiLOV/ppo')
    pl.seed_everything(args.member_seed)
    dm=au.ProtDataModule(pd.read_pickle(d/'CreiLOV_4cluster_df.pkl.gz'),128,d/'CreiLOV_EnsMLP_splits_df.pkl')
    # Encode a split once. Keep the archived loaders, shuffle order and optimizer.
    import torch
    class CachedRows(torch.utils.data.Dataset):
        def __init__(self, frame):
            self.x=torch.tensor([au.aa2ind(list(seq)) for seq in frame.Sequence],dtype=torch.long)
            self.y=torch.tensor(frame.iloc[:,8].to_numpy(dtype='float32'))
            original=au_original(frame)
            for idx in (0,len(frame)//2,len(frame)-1):
                x,y=original[idx]
                check(torch.equal(self.x[idx],x) and torch.equal(self.y[idx],y),'Reward input cache mismatch')
        def __getitem__(self, idx): return self.x[idx],self.y[idx]
        def __len__(self): return len(self.y)
    au_original=au.SeqFcnDataset
    au.SeqFcnDataset=CachedRows
    for i in range(100):
        target=Path('MLP_Reward_Models')/f'best_model_v{i}.ckpt'
        check(not target.exists(),f'{target} exists. Use a new run directory.')
        model=au.MLP(1e-6,128,2000,len(WT))
        ck=ModelCheckpoint(dirpath=target.parent,filename=target.stem,monitor='val_loss',mode='min')
        pl.Trainer(max_epochs=2000,devices=1,logger=CSVLogger('logs',name='reward',version=i),
            accelerator='gpu' if setup_torch_cuda() else 'cpu',enable_progress_bar=False,
            callbacks=[ck,EarlyStopping(monitor='val_loss',patience=400)]).fit(model,dm)
        check(target.is_file(),'Reward checkpoint missing')

def setup_torch_cuda():
    import torch
    return torch.cuda.is_available()

def holdout(fast=False):
    import numpy as np
    import pandas as pd
    import torch
    from scipy.stats import pearsonr,spearmanr
    f=pd.read_parquet('splits.parquet').query("split=='test'").copy()
    if fast:
        from fast_policy import Scorers
        scores=Scorers(ensemble(),torch.device("cuda"))(list(f.Sequence)).cpu().numpy()
    else:
        x=torch.tensor([[AA.find(c) if c in AA else 20 for c in s] for s in f.Sequence])
        with torch.inference_mode():
            scores=np.stack([torch.cat([m(b).flatten() for b in x.split(128)]).numpy() for m in ensemble()])
    f['median']=np.median(scores,axis=0); f.to_parquet('held-out.parquet',index=False)
    np.savez_compressed('held-out-members.npz',rows=f.row.to_numpy(),scores=scores)
    save('held-out.json',dict(pearson=pearsonr(f.log_mean,f['median']).statistic,spearman=spearmanr(f.log_mean,f['median']).statistic))

def anneal():
    import runpy
    import pandas as pd
    from SA_utils import mut2seq
    check(not Path('SA_trials').exists(),'SA_trials exists. Preserve or move it first.')
    runpy.run_path('authors/Running_SA.py',run_name='__main__')
    rows=[]
    for i in range(100):
        paths=list(Path('SA_trials').rglob(f'best_*_v{i}.pickle'))
        check(len(paths)==1,'Missing or ambiguous trial')
        muts,score=pickle.loads(paths[0].read_bytes())
        rows.append(dict(Trial=i,Sequence=mut2seq(WT,muts),Fitness=float(score.item())))
    f=pd.DataFrame(rows); f.to_csv('regenerated-trials.csv',index=False)
    panel(f.drop_duplicates('Sequence')).to_parquet('regenerated-panel.parquet',index=False)

def policy(args):
    import pandas as pd
    import torch
    import yaml
    import pytorch_lightning as pl
    from pytorch_lightning.loggers import CSVLogger
    from transformers import AutoModelForMaskedLM,AutoTokenizer
    stage=args.stage
    cfg=yaml.safe_load(next((HERE/'reference').glob(f'{stage}-*.yaml')).read_text())
    seed=cfg['seed']; pl.seed_everything(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('medium')
    gpu=torch.cuda.is_available()
    name=cfg.get('filepath','SFT_pretrained_ESM2_models')
    version=6 if stage=='sft' else 12
    path=Path('logs')/name/f'version_{version}'
    check(not path.exists(),f'{path} already exists. Preserve it before rerunning.')
    scorers=[] if args.fast and stage=="sft" else ensemble()
    def base(): return AutoModelForMaskedLM.from_pretrained('facebook/'+MODEL,revision=BASE_REV)
    if stage=='sft':
        from SFT_ESM2_curated_data_from_SA import SFT_ESM2,SFTDataModule
        f=panel(pd.read_parquet(f'{args.panel}-panel.parquet'))  # Also correct previously prepared panels.
        dm=SFTDataModule(f,cfg['batch_size'],seed)
        net=SFT_ESM2(ESM2=base(),reward_models=scorers,filepath=name,logger_version=version,**cfg)
    else:
        from PPO_with_psampling_and_model_saving import RLXF_PPO_ESM2
        from dataloading_RLXF_ESM2 import ProtDataModuleESM2
        cfg['sft_model_path']='sft.pt'
        state=torch.load('sft.pt',weights_only=True,map_location='cpu')
        ref=base(); ref.load_state_dict(state); ref.requires_grad_(False)
        train=base(); train.load_state_dict(state); del state
        dm=ProtDataModuleESM2(WT,1,seed)
        net=RLXF_PPO_ESM2(sft_model=ref,rl_updated_model=train,reward_models=scorers,
            tokenizer=AutoTokenizer.from_pretrained('facebook/'+MODEL,revision=BASE_REV),**cfg)
    net.gradient_scope=args.gradient_scope
    if args.gradient_scope=='optimizer':
        from clipping_control import restrict_step
        restrict_step(net, net.model_being_updated if stage=='sft' else net.rl_updated_model)
    path.mkdir(parents=True)
    save(path/'inputs.json',dict(config=cfg,gradient_scope=args.gradient_scope,mask_reference=NATURAL_CREILOV if stage=='sft' else None,panel_sha=sha(f'{args.panel}-panel.parquet') if stage=='sft' else None,
        sft_sha=sha('sft.pt') if stage=='ppo' else None,backend='resident Transformers for training and in-update evaluation'))
    class OptimizerTrace(pl.Callback):
        def on_train_epoch_start(self,trainer,module):
            network=module.model_being_updated if stage=='sft' else module.rl_updated_model
            names={id(p):n for n,p in network.named_parameters()}
            save(path/f'optimizer-epoch-{trainer.current_epoch}.json',
                 [dict(names=[names[id(p)] for p in group['params']],lr=group['lr']) for group in module.optimizer.param_groups])
    trainer=pl.Trainer(callbacks=[OptimizerTrace()],logger=CSVLogger('logs',name=name,version=version),accelerator='gpu' if gpu else 'cpu',devices=1,
        precision='16-mixed' if gpu and stage=='ppo' else '32-true', max_epochs=cfg['epochs'],log_every_n_steps=1,enable_checkpointing=False)
    trainer.fit(net,dm)
    if stage=='sft':
        net.save_sft_updated_esm2('sft.pt')
        check(Path('sft.pt').is_file(),'Missing SFT state')
    else:
        expected={k:v.shape for k,v in net.rl_updated_model.state_dict().items()}
        for ep in (0,1):
            for prefix in ('ema','non_ema'):
                saved_path=path/f'{prefix}_aligned_{MODEL}_v12_ep{ep}.pt'
                state=torch.load(saved_path,map_location='meta',weights_only=True,mmap=True)
                check({k:v.shape for k,v in state.items()}==expected,f'Invalid policy checkpoint: {saved_path}')

    if args.parent_diagnostic:
        from fast_policy import survey
        from functions import generate_high_confidence_mutant_sequences
        network=(net.model_being_updated if stage=='sft' else net.rl_updated_model).eval()
        tok=net.tokenizer
        with torch.inference_mode():
            probs=survey(network.to('cuda' if gpu else 'cpu'),WT,tok).softmax(-1).cpu()
        forced=generate_high_confidence_mutant_sequences(WT,probs,tok,MODEL,1,.9)
        save('parent-diagnostic.json',dict(policy='final non-EMA',p_C43=probs[42,tok.convert_tokens_to_ids('C')].item(),
            forced_changes=sum(a!=b for a,b in zip(WT,forced,strict=True))))

def evaluate(args):
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModelForMaskedLM,AutoTokenizer
    import functions as fn
    # This comparator uses CPU by design. No unsupported inference backend is launched on GPU.
    fn.device=torch.device('cpu')
    name=args.arm; public=name=='released'
    ref=('RomeroLab-Duke/creilov-rlxf-esm2-650m' if public else 'facebook/'+MODEL)
    model=AutoModelForMaskedLM.from_pretrained(ref,revision=ALIGNED_REV if public else BASE_REV)
    ck=None
    if name=='sft': ck=Path('sft.pt')
    elif name.startswith(('ema','non_ema')):
        prefix,ep=name.rsplit('-',1)
        ck=Path(f'logs/Aligning_SFT_ESM2s_wpPPO/version_12/{prefix}_aligned_{MODEL}_v12_ep{ep}.pt')
    if ck: model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
    tok=AutoTokenizer.from_pretrained('facebook/'+MODEL,revision=BASE_REV)
    folder=Path('evaluation')/f'{name}-{args.mutations}mut-n{args.samples}'
    (folder/'version_0').mkdir(parents=True,exist_ok=False)
    with torch.inference_mode():
        if args.fast:
            from fast_policy import evaluate_batch
            seq,scores=evaluate_batch(WT,ensemble(),model.to("cuda"),tok,folder,args.samples,args.mutations,
                                      archived_overshoot=getattr(args,'archived_overshoot',False))
        else:
            seq,scores=fn.generate_and_evaluate_mutants_p_sampling(WT,ensemble(),model,MODEL,tok,str(folder),ep=0,version=0,
            num_designs=args.samples,num_muts=args.mutations,cum_prob_threshold=.25,high_conf_threshold=.9,seed=7028)
    check(len(seq)==args.samples and all(len(s)==len(WT) and set(s)<=set(AA) for s in seq),'Invalid generated sequences')
    check(scores.shape==(100,args.samples) and np.isfinite(scores).all(),'Invalid score matrix')
    if args.fast and not getattr(args,'archived_overshoot',False):
        check(all(sum(a!=b for a,b in zip(WT,s,strict=True))==args.mutations for s in seq),
              'Sample outside requested mutation distance')
    checkpoint_id=sha(ck) if ck else (ALIGNED_REV if public else BASE_REV)
    def write_outputs(seq,scores,folder):
        f=pd.DataFrame(dict(sequence=seq,arm=name,draw=range(len(seq)),median=np.median(scores,axis=0),q05=np.quantile(scores,.05,axis=0)))
        f['distance']=[sum(a!=b for a,b in zip(WT,s,strict=True)) for s in seq]
        f['requested_distance']=args.mutations
        positions=[]
        for i in range(len(WT)):
            counts=pd.Series([s[i] for s in seq[:30]]).value_counts(normalize=True)
            positions.append(dict(position=i+1,wt=WT[i],n=min(30,len(seq)),mutation_frequency=1-counts.get(WT[i],0),
                entropy_bits=float(-(counts*np.log2(counts)).sum())))
        pd.DataFrame(positions).to_csv(folder/'positions-first30.csv',index=False)
        f.to_parquet(folder/'samples.parquet',index=False); np.save(folder/'member-scores.npy',scores)
        save(folder/'summary.json',dict(unique=f.sequence.nunique(),mean_median=f['median'].mean(),distances=f.distance.value_counts().to_dict(),
            seed=7028,checkpoint=checkpoint_id))
    write_outputs(seq,scores,folder)
    if args.fast and args.samples==1000:
        small=Path('evaluation')/f'{name}-{args.mutations}mut-n100'
        small.mkdir(exist_ok=False)
        write_outputs(seq[:100],scores[:,:100],small)


def report():
    import pandas as pd
    import matplotlib.pyplot as plt
    frames=[]
    for p in sorted(Path('evaluation').glob('*/samples.parquet')):
        f=pd.read_parquet(p); f['series']=p.parent.name;frames.append(f)
    check(bool(frames),'No completed evaluation arms')
    f=pd.concat(frames); f.to_parquet('generated.parquet',index=False)
    for (distance,n),entries in __import__('itertools').groupby(sorted(frames,key=lambda a:(a.requested_distance.iloc[0],len(a))),key=lambda a:(a.requested_distance.iloc[0],len(a))):
        fig,ax=plt.subplots(); rows=[]; entries=list(entries)
        base=next((e for e in entries if e.arm.iloc[0]=='base'),None)
        import numpy as np
        bins=np.histogram_bin_edges(np.concatenate([e['median'].to_numpy() for e in entries]),bins=30)
        for e in entries:
            name=e.arm.iloc[0]
            ref={'base':4.030,'sft':4.184,'ema-0':4.199,'ema-1':4.199,'released':4.199}.get(name) if n==100 and distance==5 else None
            ax.hist(e['median'],bins=bins,histtype='step',label=name)
            rows.append(dict(arm=name,n=len(e),unique=e.sequence.nunique(),mean=e['median'].mean(),table11_reference=ref,delta_vs_reference=e['median'].mean()-ref if ref is not None else None,
                paired_strict_win_vs_base=(e['median'].to_numpy()>base['median'].to_numpy()).mean() if base is not None and name!='base' else None))
        ax.legend(); ax.set_xlabel('Median predicted log fluorescence'); ax.set_ylabel('Draws')
        fig.savefig(f'predictions-{distance}mut-n{n}.png'); plt.close(fig)
        pd.DataFrame(rows).to_csv(f'comparison-{distance}mut-n{n}.csv',index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','reward','holdout','anneal','sft','ppo','evaluate','report'])
    p.add_argument('--fast',action='store_true',help='Use the accelerated CreiLOV pipeline in a fresh run directory')
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    p.add_argument('--panel',choices=['archived','regenerated'],default='archived')
    p.add_argument('--parent-diagnostic', action='store_true')
    p.add_argument('--gradient-scope', choices=['archived','optimizer'], default='archived')
    p.add_argument('--member-seed',type=int,default=0)
    p.add_argument('--arm',choices=['base','sft','released','ema-0','ema-1','non_ema-0','non_ema-1'],default='base')
    p.add_argument('--samples',type=int,choices=[100,1000],default=1000)
    p.add_argument('--archived-overshoot',action='store_true',help='Use original high-confidence overshoot behavior during fast evaluation')
    p.add_argument('--mutations',type=int,choices=range(1,21),default=5)
    args=p.parse_args()
    if args.archive: args.archive=args.archive.resolve()
    args.run.mkdir(parents=True,exist_ok=True); os.chdir(args.run)
    os.environ.setdefault('MPLBACKEND','Agg')
    if args.stage=='prepare': return prepare(args)
    check(json.loads(Path("manifest.json").read_text()).get("fast",False)==args.fast,"Use the same fast setting as prepare")
    torch=setup()
    invocation=args.stage if args.stage!='evaluate' else f'evaluate-{args.arm}-{args.mutations}mut-n{args.samples}'
    save(f'invocation-{invocation}.json',dict(args=vars(args),torch=torch.__version__,python=sys.version,
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,lock_sha=sha(HERE/'uv.lock')))
    if args.fast and args.stage=='reward':
        from fast_reward import run
        run(args.member_seed)
    elif args.stage=='reward': reward(args)
    elif args.stage=='holdout': holdout(args.fast)
    elif args.stage=='anneal': anneal()
    elif args.stage in ('sft','ppo'): policy(args)
    elif args.stage=='evaluate': evaluate(args)
    else: report()
if __name__=='__main__':
    main()
