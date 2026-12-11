"""Tiny regression for the accepted-action replay path; no checkpoint downloads."""

import unittest
from types import SimpleNamespace
import torch
from implementation.ppo.fast_policy import replay_accepted


class TinyMLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(33, 12)
        self.head = torch.nn.Linear(12, 33)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(logits=self.head(self.emb(input_ids)))


class ReplayTest(unittest.TestCase):
    def test_indexed_write_and_backward(self):
        torch.manual_seed(17)
        actor = TinyMLM()
        ref = TinyMLM().requires_grad_(False)
        module = SimpleNamespace(rl_updated_model=actor, fixed_model=ref)
        ids = torch.tensor([[0, 5, 7, 2]])
        records = [(ids, (0, 0, 1, 0)), (ids, (0, 1, 2, 4)), (ids, (1, 0, 1, 8))]
        ratios = torch.zeros(2, 2, dtype=torch.bfloat16)
        fixed = torch.zeros(2, 2, 20, dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = replay_accepted(module, records, ratios, fixed)
            want = []
            for x, (_, _, pos, aa) in records:

                def logp(net):
                    return net(x, None).logits[0, pos, 4:24].log_softmax(-1).bfloat16()

                want.append((logp(actor)[aa] - logp(ref)[aa]).exp())
        torch.testing.assert_close(out.flatten()[:3], torch.stack(want).to(out.dtype))
        self.assertEqual(out[1, 1].item(), 0)
        out.float().sum().backward()
        self.assertTrue(torch.isfinite(actor.head.weight.grad).all())
        self.assertGreater(actor.head.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(ref.head.weight.grad)


if __name__ == "__main__":
    unittest.main()
