"""Isolate the accelerated source transformations from the archived training path."""


def stage_source(name, source):
    """Edit only the pinned, staged copies. Original release files stay untouched."""
    import ast

    if name.startswith("SFT_ESM2"):
        source = source.replace("num_workers=32", "num_workers=0")
        source = source.replace(
            "loss = F.cross_entropy(masked_logits, masked_labels)",
            "losses = F.cross_entropy(masked_logits, masked_labels, reduction='none')\n        loss = losses.mean()",
        )
        source = source.replace(
            "            losses = F.cross_entropy(masked_logits, masked_labels, reduction='none')",
            "            # Reuse the unreduced token losses.",
        )
    isppo = name.startswith("PPO_with_")
    if not (isppo or name.startswith("SFT_ESM2")):
        return source
    if isppo:
        # Keep the serial sampler's decisions, defer differentiable work until
        # the exact masked input for each accepted decision is known.
        start = source.index(
            "            for seq in rl_sequences_with_high_confidence_mutations:"
        )
        end = source.index(
            "            # Generate designs with 5 mutations from fixed model", start
        )
        body = source[start:end]
        body = body.replace(
            "                    rl_outputs = self.rl_updated_model(**inputs)",
            "                    with torch.no_grad():\n                        rl_outputs = self.rl_updated_model(**inputs)",
        )
        a = body.index(
            "                    # Calculate log prob for amino acid mutation for fixed model"
        )
        b = body.index("                    else:", a)
        body = (
            body[:a]
            + """                    new_mut_idx = self.hamming_distance(mutated_seq, self.WT)
                    if new_mut_idx > mut_idx:
                        masked_pos[seq_idx,mut_idx]=selected_pos
                        sampled_idxs[seq_idx,mut_idx]=sampled_idx
                        records.append((inputs.input_ids,(seq_idx,mut_idx,selected_pos+1,sampled_idx)))
                        mut_idx=new_mut_idx
"""
            + body[b:]
        )
        source = (
            source[:start]
            + "            records=[]\n"
            + body
            + "            from implementation.ppo.fast_policy import replay_accepted\n"
            "            ratios=replay_accepted(self,records,ratios,fixed_probs)\n"
            + source[end:]
        )

    class Optimize(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            if isppo and node.name in (
                "initial_log_probabilities",
                "new_log_probabilities",
            ):
                fixed = node.name.startswith("initial")
                node.body = ast.parse(
                    f"from implementation.ppo.fast_policy import policy_survey\nreturn policy_survey(self, self.WT if sequence is None else sequence, {fixed})"
                ).body
                return node
            if isppo and node.name == "reward":
                j = next(
                    i
                    for i, t in enumerate(node.body)
                    if isinstance(t, ast.Assign)
                    and ast.unparse(t.targets[0]) == "predicted_WT_fitness"
                )
                node.body = (
                    ast.parse("""from implementation.ppo.fast_policy import Scorers
if not hasattr(self,'_scorers'):
    self._scorers=Scorers(self.reward_models,self.device)
both=self._scorers(mutated_seqs+pretrained_mutated_seqs)
scores_tensor,pre_scores_tensor=both.split([len(mutated_seqs),len(pretrained_mutated_seqs)],dim=1)
""").body
                    + node.body[j:]
                )
                return node
            return self.generic_visit(node)

        def visit_Assign(self, node):
            if ast.unparse(node.targets[0]) == "new_log_SM_states":
                return ast.copy_location(ast.Pass(), node)
            return node

        def visit_Expr(self, node):
            expr = ast.unparse(node.value)
            if isppo and expr == "ppo_loss.backward()":
                return ast.copy_location(
                    ast.parse(
                        "with torch.autocast(device_type=self.device.type, enabled=False):\n    ppo_loss.backward()"
                    ).body[0],
                    node,
                )
            if (
                expr.startswith(
                    (
                        "self.generate_heatmap(",
                        "print('Saved heatmap",
                        "print(f'Saved heatmap",
                    )
                )
                or isppo
                and (
                    expr == "torch.cuda.empty_cache()"
                    or expr
                    in [
                        f"self.{k}.to('cpu')"
                        for k in ("rl_updated_model", "fixed_model", "ema")
                    ]
                )
            ):
                return ast.copy_location(ast.Pass(), node)
            return node

    return ast.unparse(Optimize().visit(ast.parse(source))) + "\n"
