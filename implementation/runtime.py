"""Pinned release identifiers and run-local I/O shared across stages."""

import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CONFIGS = HERE / "configs"
ROOT = HERE.parent
REV = "ccf68ae56917f5794deadd5d91b1074924d43703"
ARCHIVE_SHA = "359d04d5f0623d1764d45f1c0138ead5c19c2af57dc63cbb213dc9832fc0e6e6"
BASE_REV = "08e4846e537177426273712802403f7ba8261b6c"
ALIGNED_REV = "146b8b5b739719e1a0e9986eaff88a70c3b8cd67"
MODEL = "esm2_t33_650M_UR50D"
WT = "MAGLRHTFVVADATLPDCPLVYASEGFYAMTGYGPDEVLGHNARFLQGEGTDPKEVQKIRDAIKKGEACSVRLLNYRKDGTPFWNLLTVTPIKTPDGRVSKFVGVQVDVTSKTEGKALA"
assert WT[42] == "A"
NATURAL_CREILOV = WT[:42] + "C" + WT[43:]
AA = "ACDEFGHIKLMNPQRSTVWY"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=str) + "\n")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup():
    a = Path("authors").resolve()
    check(a.is_dir(), "Run prepare first")
    sys.path.insert(0, str(a))
    import torch

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    return torch


def study_directory(root):
    return root / "implementation"


def sft_checkpoint(root):
    return study_directory(root) / "sft.pt"


def extension_checkpoint(root):
    return root / "extension/latest.pt"
