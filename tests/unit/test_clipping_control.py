import unittest
from types import SimpleNamespace
import pandas as pd
import torch
from implementation.ppo.clipping_control import restrict_step
from implementation.runtime import WT
from implementation.supervised_finetuning.panel import panel


class Controls(unittest.TestCase):
    def test_mask(self):
        for letter in "ACS":
            s = list(WT)
            s[42] = letter
            for i in range(5 - int(letter != "A")):
                s[i] = "C" if WT[i] != "C" else "W"
            f = panel(pd.DataFrame({"Sequence": ["".join(s)]}))
            masked = f.Masked_Sequence.iloc[0].replace("<mask>", "_")
            self.assertEqual(masked[42], "C" if letter == "C" else "_")
            self.assertEqual(masked[:42].count("_"), 5 - int(letter != "A"))
            self.assertEqual(f.Sequence.iloc[0], "".join(s))

    def test_step_and_epoch_unlock(self):
        layer = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD([layer.bias], lr=0.1)
        module = SimpleNamespace(optimizer=opt)

        def step():
            opt.zero_grad()
            layer(torch.ones(1, 2)).sum().backward()

        module.training_step = step
        restrict_step(module, layer)
        module.training_step()
        self.assertIsNone(layer.weight.grad)
        self.assertTrue(layer.weight.requires_grad)
        opt.add_param_group({"params": [layer.weight]})
        module.training_step()
        self.assertTrue(torch.equal(layer.weight.grad, torch.ones_like(layer.weight)))


if __name__ == "__main__":
    unittest.main()
