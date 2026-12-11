"""Check the authors' measured fluorescence and quantum-yield tables."""

from implementation.runtime import check


def assay(d):
    import numpy as np
    import pandas as pd
    from python_calamine import CalamineWorkbook

    w = CalamineWorkbook.from_path(str(d / "experimental_data/experiment_data.xlsb"))

    def frame(name):
        r = w.get_sheet_by_name(name).to_python()
        return pd.DataFrame(r[1:], columns=r[0])

    f = frame("in_vivo_data")
    f = f[f.Model != ""].copy()
    rr = []
    for _, r in f.iterrows():
        vals = []
        for i in (1, 2, 3):
            v = float(r[f"normalized_score_rep{i}"])
            vals.append(v)
            rr.append(
                dict(
                    id=r.ID,
                    model=r.Model,
                    plate=r.plate,
                    replicate=i,
                    normalized=v,
                    fluorescence=r[f"F495_rep{i}"],
                    od=r[f"OD600_rep_{i}"],
                )
            )
        check(
            np.isclose(np.mean(vals), float(r.Average), atol=1e-5),
            "Workbook replicate mean mismatch",
        )
    reps = pd.DataFrame(rr)
    reps["ratio"] = reps.fluorescence / reps.od
    for plate, g in reps.groupby("plate"):

        def control(name):
            v = g[g.model == name].set_index("replicate").ratio
            return v.mean() if plate == 0 else g.replicate.map(v)

        empty, wt = control("Empty Plasmid"), control("WT")
        reps.loc[g.index, "recomputed"] = (g.ratio - empty) / (wt - empty)
    check(
        np.allclose(reps.normalized, reps.recomputed, atol=1e-8),
        "Raw assay normalization mismatch",
    )
    reps.to_csv("assay-replicates.csv", index=False)
    f[["ID", "Model", "plate", "Num_of_mutations", "Average", "SD"]].to_csv(
        "assay-variants.csv", index=False
    )
    from scipy.stats import ttest_ind

    designs = f[f.Model.str.contains("ESM2|VAE", regex=True)].copy()
    designs["bin"] = np.where(
        designs.Average < 0.69,
        "low",
        np.where(designs.Average > 1, "above_wt", "intermediate"),
    )
    bins = (
        designs.groupby(["Model", "Num_of_mutations", "bin"])
        .size()
        .unstack(fill_value=0)
    )
    bins.to_csv("assay-bins.csv")
    tests = []
    for family in ("ESM2", "VAE"):
        for n, g in designs[designs.Model.str.contains(family)].groupby(
            "Num_of_mutations"
        ):
            a = g[g.Model.str.startswith("Aligned")].Average.astype(float)
            b = g[g.Model.str.startswith("Pretrained")].Average.astype(float)
            tests.append(
                dict(
                    family=family,
                    mutations=n,
                    aligned_n=len(a),
                    base_n=len(b),
                    two_sided_equal_variance_p=ttest_ind(a, b, equal_var=True).pvalue,
                )
            )
    pd.DataFrame(tests).to_csv("assay-tests.csv", index=False)
    q = frame("in_vitro_for_plotting")
    check(
        np.allclose(
            q[["QY_rep_1", "QY_rep_2", "QY_rep_3"]].astype(float).mean(axis=1),
            q.QY_average.astype(float),
        ),
        "QY replicate mean mismatch",
    )
    q.to_csv("quantum-yield.csv", index=False)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    groups = f[f.Model.str.contains("ESM2|VAE", regex=True)].groupby(
        ["Model", "Num_of_mutations"]
    )
    for j, ((m, n), g) in enumerate(groups):
        ax.scatter([j] * len(g), g.Average, label=f"{m} {int(n)}")
    ax.axhline(1, color="gray")
    ax.set_ylabel("Published fluorescence relative to WT")
    ax.set_xticks([])
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("assay.png")
    plt.close(fig)
