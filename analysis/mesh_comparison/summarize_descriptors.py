"""Reproduce Supporting Information Table S12 and the patch-floor result.

Table S12 summarises, within each descriptor family, the Spearman correlation
between the mesh-based descriptor and the published descriptor across the 324
structures. Circular-variance descriptors are reported on their own row and
held out of the others, as in the table.

The patch-count figures come from patch_floor_final.csv: how much agreement
improves when connected components below ten mesh vertices are not counted.
"""
import sys
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent


def table_s12(path):
    g = pd.read_csv(path).groupby("family").MESH_MODEL_vs_pub
    t = pd.DataFrame({"n": g.size(), "median": g.median(),
                      "lo": g.min(), "hi": g.max()})
    return t.sort_values("median", ascending=False)


def patch_floor(path):
    """Median per-descriptor Spearman for patch counts, raw and floored."""
    d = pd.read_csv(path)
    d = d[d.channel != "CV"]          # reported on its own row in Table S12
    out = {}
    for lab, (a, b) in {"raw": ("geo_1", "pub_1"),
                        "floored": ("geo_f", "pub_f")}.items():
        v = [spearmanr(g[a], g[b]).statistic
             for _, g in d.groupby(["channel", "region"])]
        out[lab] = pd.Series(v).median()
    return out, d.structure.nunique(), d.groupby(["channel", "region"]).ngroups


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        HERE / "descriptor_agreement_by_descriptor.csv"
    t = table_s12(src)
    print("Table S12  Agreement between mesh-based and published descriptors")
    print(f"{'Descriptor family':<28}{'n':>4}{'Median':>9}  Range")
    for fam, r in t.iterrows():
        print(f"{fam:<28}{int(r.n):>4}{r['median']:>9.3f}  "
              f"{r.lo:.3f}-{r.hi:.3f}")
    print(f"{int(t.n.sum())} geometry-dependent descriptors\n")

    fl = HERE / "patch_floor_final.csv"
    if fl.exists():
        pf, ns, nd = patch_floor(fl)
        print(f"Patch counts, {nd} descriptors over {ns} structures")
        print(f"  no minimum component size        {pf['raw']:.3f}")
        print(f"  components below 10 vertices cut {pf['floored']:.3f}")
