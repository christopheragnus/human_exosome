import pytest
import json

import numpy as np
from scipy.spatial.transform import Rotation

from human_exosome.assembly.alignment import fit, relative_transform
from human_exosome.assembly.interaction_graph import group_candidates
from human_exosome.assembly.restraints import load_links, write_assembly_links
from human_exosome.assembly.scoring import pae_score, confidence_scores
from human_exosome.config import Config
from human_exosome.domains.segmentation import pae_cuts, partition, segmented_schema
from human_exosome.evaluation.chain_mapping import equivalent_assignment
from human_exosome.evaluation.statistics import distributions
from human_exosome.msa import ROOT
from human_exosome.subunits import load_subunits


def test_directional_pae_and_authors_method():
    a, b = np.arange(2), np.arange(2, 5)
    pae = np.full((5, 5), 2.0)
    pae[np.ix_(a, b)] = 4
    pae[np.ix_(b, a)] = 10
    p = dict(pae=pae, plddt=np.full(5, 80), iptm=0.4)
    result = confidence_scores(p, np.zeros((5, 3)), a, b, 3)
    assert result["inter_pae"] == pae_score(7)
    assert result["authors_pae"] == pae_score((7 + 2 + 2) / 3)
    assert result["iptm"] is None
    assert pae_score(25) == 1


def test_column_transform_round_trip_and_weighting():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(20, 3))
    b = rng.normal(size=(20, 3))
    ra = Rotation.from_euler("xyz", [0.3, -0.4, 0.5])
    rb = Rotation.from_euler("xyz", [-0.5, 0.1, 0.9])
    ta, tb = np.array([3, 5, 1]), np.array([-1, 4, 7])
    w = np.full(20, 90.0)
    for mode in ("all", "high", "weighted"):
        f1 = fit(a, ra.apply(a) + ta, w, w, mode)
        f2 = fit(b, rb.apply(b) + tb, w, w, mode)
        result = relative_transform(f1, f2)
        result[1] *= -1
        np.testing.assert_allclose(
            Rotation.from_euler("xyz", result[:3]).apply(b) + result[3:],
            ra.inv().apply(rb.apply(b) + tb - ta),
            atol=1e-9,
        )


def test_nonoverlapping_domains_and_disorder():
    m = np.full((160, 160), 14.0)
    m[:80, :80] = m[80:, 80:] = 1
    assert pae_cuts(m, min_length=35) == [80]
    assert pae_cuts(m, min_length=35, disorder=[(80, 80)]) == [80]
    assert partition(160, [80]) == [(1, 80), (81, 160)]
    units = load_subunits(ROOT / "data/exo11/subunits.json")
    schema = segmented_schema(units, ["RRP44"], "annotation", {})
    segments = [v for k, v in schema.items() if k.startswith("RRP44")]
    assert len(segments) == 4
    assert "".join(v["sequence"] for v in segments) == units["RRP44"].sequence
    assert all(s["chain_names"] == ["J"] for s in segments)
    assert all(
        a["start_res"] + len(a["sequence"]) == b["start_res"]
        for a, b in zip(segments, segments[1:])
    )


def test_independent_experimental_links(tmp_path):
    units = load_subunits(ROOT / "data/exo9/subunits.json")
    rows = load_links(ROOT / "data/references/exo9-xl.tsv", units)
    out = tmp_path / "crosslinks.txt"
    write_assembly_links(rows, out)
    assert len(rows) == 3
    train = {
        tuple(sorted((r.chain_a, r.chain_b))) for r in rows if r.split == "assembly"
    }
    hold = {tuple(sorted((r.chain_a, r.chain_b))) for r in rows if r.split == "holdout"}
    assert train and hold and not train & hold
    assert len(out.read_text().splitlines()) == sum(r.split == "assembly" for r in rows)


def test_symmetry_and_replicates():
    units = load_subunits(ROOT / "data/pnpase/subunits.json")
    rng = np.random.default_rng(5)
    x = {(c, i): rng.normal(size=3) for c in "ABC" for i in range(6)}
    perm = dict(A="C", B="A", C="B")
    assert (
        equivalent_assignment(units, x, {(perm[c], i): p for (c, i), p in x.items()})
        == perm
    )
    row = dict(tm_score_native=1, mean_dockq_observed=1, ca_rmsd_angstrom=0, ca_lddt=1)
    assert (
        distributions([[row] * 5, [row] * 5])["tm_score_native"]["top_rank_by_seed"][
            "n"
        ]
        == 2
    )


def test_exo11_mapping_and_graph():
    units = load_subunits(ROOT / "data/exo11/subunits.json")
    c = Config.load(ROOT / "configs/exo11.yaml")
    assert json.loads(c.experiment.reference_pdb.with_suffix(".json").read_text())[
        "chains"
    ]["K"] == dict(accession="Q01780", author_chain="J")

    def edge(pair):
        return dict(
            pair=pair,
            scores=dict(iptm=0.8, authors_pae=80),
            transforms=dict(upstream="0 0 0 1 2 3"),
        )

    r = [edge("CSL4_I_plus_MTR3_F"), edge("MTR3_F_plus_RRP46_D")]
    assert group_candidates(r, units, 800, 1)[0]["names"] == ("CSL4", "MTR3", "RRP46")
    assert not group_candidates(r, units, 500, 1)


def test_failed_assembly_retains_transformation_library(tmp_path, monkeypatch):
    from human_exosome.assembly import combfold

    config = Config.load(ROOT / "configs/exo9.yaml")
    config.output.directory = tmp_path

    def run(_config, _script, *args):
        out = args[-1]
        lib = out / "_unified_representation"
        lib.mkdir(parents=True)
        (lib / "output.log").write_text("no complete solution")

    monkeypatch.setattr(combfold, "upstream", run)
    with pytest.raises(RuntimeError, match="no ranked assemblies"):
        combfold.assemble(config, [])
    assert not (tmp_path / "assembly").exists()
    assert (
        len(
            list(
                tmp_path.glob("unranked-assembly-*/_unified_representation/output.log")
            )
        )
        == 1
    )
