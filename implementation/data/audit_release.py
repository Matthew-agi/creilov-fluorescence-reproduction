"""Read-only CreiLOV reference audit. Usage: python -m implementation.data.audit_release ARCHIVE_ROOT
ARCHIVE_ROOT contains paper_analysis/ (or is paper_analysis/ itself).
Requires PyYAML and python-calamine. No torch, checkpoint or GPU needed.
"""

import argparse, csv, hashlib, json, pickle, pickletools
from collections import defaultdict
from pathlib import Path
import yaml
from python_calamine import CalamineWorkbook


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    root = ap.parse_args().root
    if (root / "paper_analysis").is_dir():
        root = root / "paper_analysis"
    root = root / "CreiLOV"
    splits = (root / "ppo/CreiLOV_EnsMLP_splits_df.pkl").read_bytes()
    allowed = {
        "PROTO",
        "FRAME",
        "EMPTY_LIST",
        "MEMOIZE",
        "MARK",
        "BININT",
        "BININT1",
        "BININT2",
        "APPENDS",
        "APPEND",
        "STOP",
        "TUPLE3",
    }
    assert {op.name for op, _, _ in pickletools.genops(splits)} <= allowed
    split = pickle.loads(splits)
    sizes = list(map(len, split))
    assert sizes == [6925, 7202, 2401] and len(set().union(*split)) == sum(sizes)
    base = root / "simulated_annealing/simulated_annealing_trials"
    with (base / "unique_designs_from_100_SA_trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["Sequence"] for r in rows}) == 86
    for kind, rel in [
        ("sft", "sft/logs/SFT_pretrained_ESM2_models/version_6"),
        ("ppo", "ppo/logs/Aligning_SFT_ESM2s_wpPPO/version_12"),
    ]:
        cfg = yaml.safe_load((root / rel / "hparams.yaml").read_text())
        reference = next(
            (Path(__file__).resolve().parents[1] / "configs").glob(f"{kind}-*.yaml")
        )
        assert cfg == yaml.safe_load(reference.read_text())
    path = root / "experimental_data/experiment_data.xlsb"
    sheet = (
        CalamineWorkbook.from_path(str(path))
        .get_sheet_by_name("in_vivo_data")
        .to_python()
    )
    arms = defaultdict(list)
    for values in sheet[1:]:
        row = dict(zip(sheet[0], values))
        if row["Model"] in {"Aligned_ESM2_(650M)", "Pretrained_ESM2_(650M)"}:
            arms[(row["Model"], int(row["Num_of_mutations"]))].append(
                float(row["Average"])
            )
    counts = {
        f"{k[0]}_{k[1]}": {"n": len(v), "above_wt": sum(a > 1 for a in v)}
        for k, v in sorted(arms.items())
    }
    assert sorted(
        (k[0], k[1], len(v), sum(a > 1 for a in v)) for k, v in arms.items()
    ) == [
        ("Aligned_ESM2_(650M)", 5, 10, 6),
        ("Aligned_ESM2_(650M)", 10, 10, 3),
        ("Pretrained_ESM2_(650M)", 5, 10, 0),
        ("Pretrained_ESM2_(650M)", 10, 10, 0),
    ]
    print(
        json.dumps(
            dict(
                split_counts=sizes,
                unique_sft_examples=len(rows),
                assay=counts,
                workbook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
