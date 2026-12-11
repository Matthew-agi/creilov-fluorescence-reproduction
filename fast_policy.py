"""Accelerated operations for the pinned CreiLOV study only."""
import random
import numpy as np
import torch
import torch.nn.functional as F

@torch.no_grad()
def survey(model,seq,tok):
    device=next(model.parameters()).device
    ids=tok(seq,return_tensors='pt').input_ids.to(device)
    n=len(seq)
    if ids.shape[1]!=n+2: raise ValueError('Unexpected CreiLOV tokenization')
    positions=torch.arange(n,device=device)
    x=ids.expand(n,-1).clone()
    x[positions,positions+1]=tok.mask_token_id
    return model(input_ids=x,attention_mask=torch.ones_like(x)).logits[positions,positions+1]

@torch.no_grad()
def policy_survey(module,seq,fixed):
    model=module.fixed_model if fixed else module.rl_updated_model
    model.to(module.device).eval()
    try: return survey(model,seq,module.tokenizer)[:,4:24].log_softmax(-1).bfloat16()
    finally:
        if not fixed: model.train()

class Scorers:
    def __init__(self,models,device):
        # Input shared across all 100 MLPs. Fold the member and hidden axes
        # into a single large matrix multiplication and keep the weights resident.
        self.w=torch.cat([m.linear_1.weight.detach() for m in models]).to(device)
        self.b=torch.cat([m.linear_1.bias.detach() for m in models]).to(device)
        self.v=torch.cat([m.linear_2.weight.detach() for m in models]).to(device)
        self.c=torch.cat([m.linear_2.bias.detach() for m in models]).to(device)
    @torch.no_grad()
    def __call__(self,seqs):
        from reproduce import AA
        d=self.w.device
        idx=torch.tensor([[AA.index(c) if c in AA else 20 for c in seq] for seq in seqs],device=d)
        batch=idx
        x=F.one_hot(batch,21).flatten(1).to(self.w.dtype)
        h=F.linear(x,self.w,self.b).relu().reshape(len(x),len(self.c),400)
        return ((h*self.v).sum(-1)+self.c).T.contiguous().float()

def edit_probabilities(model,ids,pos):
    """Split only when the live allocator cannot serve this inference batch."""
    try:
        logits=model(input_ids=ids,attention_mask=torch.ones_like(ids)).logits
        return logits[torch.arange(len(ids),device=ids.device),pos,4:24].softmax(-1)
    except torch.cuda.OutOfMemoryError:
        if len(ids)==1: raise
    # Outside the exception scope so the failed forward's frame is released.
    torch.cuda.empty_cache()
    pivot=len(ids)//2
    return torch.cat([edit_probabilities(model,ids[:pivot],pos[:pivot]),
                      edit_probabilities(model,ids[pivot:],pos[pivot:])])

def sample_edit_subsets(parent, proposed, distance, count, seed):
    """Sample equally likely subsets of the parent-survey substitutions."""
    sites = [i for i, (original, replacement) in enumerate(zip(parent, proposed, strict=True))
             if original != replacement]
    rng = random.Random(seed)
    sequences = []
    for _ in range(count):
        letters = list(parent)
        for site in rng.sample(sites, distance):
            letters[site] = proposed[site]
        sequences.append(''.join(letters))
    return sequences


@torch.inference_mode()
def evaluate_batch(wt,models,model,tok,folder,n,distance,seed=7028,*,archived_overshoot=False):
    import functions as fn
    # Standard vLLM pooling output does not supply the original ESM MLM head's
    # position-specific 33 vocabulary logits. Resident HF MLM on this path.
    d=next(model.parameters()).device
    model.eval(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    p=survey(model,wt,tok).softmax(-1).cpu()
    start=fn.generate_high_confidence_mutant_sequences(wt,p,tok,None,n,.9)
    proposed_count = sum(a != b for a, b in zip(wt, start, strict=True))
    if proposed_count > distance and not archived_overshoot:
        sequences = sample_edit_subsets(wt, start, distance, n, seed)
        return sequences, Scorers(models, d)(sequences).cpu().numpy()
    if start!=wt: p=survey(model,start,tok).softmax(-1).cpu()
    wtids=tok.convert_tokens_to_ids(list(wt))
    weights=(p.sum(-1)-p[torch.arange(len(wt)),wtids]).tolist()
    site_weights=torch.tensor([w if w>.25 else 0. for w in weights],device=d)
    reachable=sum(a!=b or w>.25 for a,b,w in zip(start,wt,weights,strict=True))
    if reachable<distance:
        raise ValueError(f'Evaluation requires {distance} differences but at most {reachable} sites are reachable')
    ids=tok(start,return_tensors='pt').input_ids.to(d).expand(n,-1).clone()
    parent=tok(wt,return_tensors='pt').input_ids.to(d)
    if start!=wt and (ids.shape[1]!=len(wt)+2): raise ValueError('Unexpected template tokens')
    # Process the first 100 as a group so the 100-draw report is a genuine prefix.
    for lo,hi in ((0,min(100,n)),(min(100,n),n)):
        chunk=ids[lo:hi]
        active=((chunk!=parent).sum(1)<distance).nonzero().flatten()
        while active.numel():
            members=active
            pos=torch.multinomial(site_weights,len(members),replacement=True)+1
            x=chunk[members]
            a=torch.arange(len(x),device=d)
            x[a,pos]=tok.mask_token_id
            probs=edit_probabilities(model,x,pos)
            chunk[members,pos]=torch.multinomial(probs,1).flatten()+4
            active=((chunk!=parent).sum(1)<distance).nonzero().flatten()
    seq=[''.join(tok.convert_ids_to_tokens(row)) for row in ids[:,1:-1].cpu().tolist()]
    return seq,Scorers(models,d)(seq).cpu().numpy()

def stage_source(name,source):
    """Edit only the pinned, staged copies. Original release files stay untouched."""
    import ast
    if name.startswith('SFT_ESM2'):
        source=source.replace('num_workers=32','num_workers=0')
        source=source.replace('loss = F.cross_entropy(masked_logits, masked_labels)',
            "losses = F.cross_entropy(masked_logits, masked_labels, reduction='none')\n        loss = losses.mean()")
        source=source.replace("            losses = F.cross_entropy(masked_logits, masked_labels, reduction='none')", "            # Reuse the unreduced token losses.")
    isppo=name.startswith('PPO_with_')
    if not (isppo or name.startswith('SFT_ESM2')): return source
    if isppo:
        # Keep the serial sampler's decisions, defer differentiable work until
        # the exact masked input for each accepted decision is known.
        start=source.index('            for seq in rl_sequences_with_high_confidence_mutations:')
        end=source.index('            # Generate designs with 5 mutations from fixed model',start)
        body=source[start:end]
        body=body.replace('                    rl_outputs = self.rl_updated_model(**inputs)',
            '                    with torch.no_grad():\n                        rl_outputs = self.rl_updated_model(**inputs)')
        a=body.index('                    # Calculate log prob for amino acid mutation for fixed model')
        b=body.index('                    else:',a)
        body=body[:a]+"""                    new_mut_idx = self.hamming_distance(mutated_seq, self.WT)
                    if new_mut_idx > mut_idx:
                        masked_pos[seq_idx,mut_idx]=selected_pos
                        sampled_idxs[seq_idx,mut_idx]=sampled_idx
                        records.append((inputs.input_ids,(seq_idx,mut_idx,selected_pos+1,sampled_idx)))
                        mut_idx=new_mut_idx
"""+body[b:]
        source=(source[:start]+'            records=[]\n'+body+
                '            from fast_policy import replay_accepted\n'
                '            ratios=replay_accepted(self,records,ratios,fixed_probs)\n'+source[end:])
    class Optimize(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            if isppo and node.name in ('initial_log_probabilities','new_log_probabilities'):
                fixed=node.name.startswith('initial')
                node.body=ast.parse(f'from fast_policy import policy_survey\nreturn policy_survey(self, self.WT if sequence is None else sequence, {fixed})').body
                return node
            if isppo and node.name=='reward':
                j=next(i for i,t in enumerate(node.body) if isinstance(t,ast.Assign) and ast.unparse(t.targets[0])=='predicted_WT_fitness')
                node.body=ast.parse("""from fast_policy import Scorers
if not hasattr(self,'_scorers'):
    self._scorers=Scorers(self.reward_models,self.device)
both=self._scorers(mutated_seqs+pretrained_mutated_seqs)
scores_tensor,pre_scores_tensor=both.split([len(mutated_seqs),len(pretrained_mutated_seqs)],dim=1)
""").body+node.body[j:]
                return node
            return self.generic_visit(node)
        def visit_Assign(self,node):
            if ast.unparse(node.targets[0])=='new_log_SM_states':
                return ast.copy_location(ast.Pass(),node)
            return node
        def visit_Expr(self,node):
            expr=ast.unparse(node.value)
            if isppo and expr=='ppo_loss.backward()':
                return ast.copy_location(ast.parse("with torch.autocast(device_type=self.device.type, enabled=False):\n    ppo_loss.backward()").body[0],node)
            if (expr.startswith(('self.generate_heatmap(', 'print(\'Saved heatmap','print(f\'Saved heatmap')) or
                    isppo and (expr=="torch.cuda.empty_cache()" or expr in
                    [f"self.{k}.to('cpu')" for k in ('rl_updated_model','fixed_model','ema')])):
                return ast.copy_location(ast.Pass(),node)
            return node
    return ast.unparse(Optimize().visit(ast.parse(source)))+'\n'

def replay_accepted(module,records,ratios,fixed_probs):
    """Evaluate accepted actions at their original masked contexts, before PPO updates."""
    from torch.utils.checkpoint import checkpoint
    def actor(ids,pos,_grad_anchor):
        net=module.rl_updated_model
        previous=net.training
        try:
            net.eval()
            out=net(input_ids=ids,attention_mask=torch.ones_like(ids)).logits
            return out[torch.arange(len(ids),device=ids.device),pos,4:24].log_softmax(-1).bfloat16()
        finally: net.train(previous)
    from itertools import groupby
    for _,items in groupby(records,key=lambda item:item[1][0]):
        part=list(items)  # One trajectory per backward-recomputed encoder batch.
        inputs,coords=zip(*part)
        ids=torch.cat(inputs)
        row,slot,pos,aa=torch.as_tensor(coords,device=ids.device).T
        ix=torch.arange(len(ids),device=ids.device)
        with torch.no_grad():
            out=module.fixed_model.eval()(input_ids=ids,attention_mask=torch.ones_like(ids)).logits
            ref=out[ix,pos,4:24].log_softmax(-1).bfloat16()
            fixed_probs[row,slot]=ref.to(fixed_probs.dtype)
        # The ids are integers. Reentrant replay needs one differentiable input
        # to run the actor backward. The scalar does not enter the objective.
        anchor=torch.zeros((),device=ids.device,requires_grad=True)
        with torch.autocast(device_type=ids.device.type,enabled=torch.is_autocast_enabled(ids.device.type),
                            dtype=torch.get_autocast_dtype(ids.device.type),cache_enabled=False):
            p=checkpoint(actor,ids,pos,anchor,use_reentrant=True,preserve_rng_state=False)
        ratios[row,slot]=(p[ix,aa]-ref[ix,aa]).exp().to(ratios.dtype)
    return ratios
