"""Evaluate assembled coordinates in the canonical EXO9 residue numbering."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from Bio import Align
from Bio.Data.PDBData import protein_letters_3to1_extended
from Bio.PDB import PDBParser
from DockQ.DockQ import load_PDB, run_on_all_native_interfaces
from scipy.spatial import cKDTree
from tmtools import tm_align


def canonical_coordinates(path, units, normalized):
    model = PDBParser(QUIET=True).get_structure("complex", path)[0]
    canonical = {c: u for u in units.values() for c in u.chain_names}
    coords, mapping, renumber = {}, {}, {}
    aligner = Align.PairwiseAligner(
        mode="local",
        match_score=3,
        mismatch_score=-3,
        open_gap_score=-8,
        extend_gap_score=-0.1,
    )
    for chain, unit in canonical.items():
        if chain not in model:
            continue
        residues = [
            r
            for r in model[chain]
            if "CA" in r and r.resname in protein_letters_3to1_extended
        ]
        observed = "".join(protein_letters_3to1_extended[r.resname] for r in residues)
        if not observed:
            continue
        matches = aligner.align(unit.sequence, observed)[0].indices
        pairs = [(int(i), residues[j]) for i, j in matches.T if i >= 0 and j >= 0]
        identities = sum(
            unit.sequence[i] == protein_letters_3to1_extended[r.resname]
            for i, r in pairs
        )
        if not pairs or identities / len(pairs) < 0.85:
            raise ValueError(f"{path}: chain {chain} does not match {unit.name}")
        mapping[chain] = []
        for i, residue in pairs:
            position = i + unit.start_res
            _, number, insertion = residue.id
            coords[chain, position] = residue["CA"].coord.astype(float)
            mapping[chain].append([position, number, insertion.strip()])
            renumber[chain, number, insertion] = position

    lines, heavy, chains = [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")) or line[16] not in " A":
            continue
        key = (line[21], int(line[22:26]), line[26])
        if (
            key not in renumber
            or line[17:20].strip() not in protein_letters_3to1_extended
        ):
            continue
        lines.append("ATOM  " + line[6:22] + f"{renumber[key]:4d} " + line[27:])
        if line[76:78].strip() not in ("H", "D"):
            heavy.append([float(line[i : i + 8]) for i in (30, 38, 46)])
            chains.append(key[0])
    normalized.write_text("\n".join(lines + ["END"]) + "\n")
    return coords, mapping, np.asarray(heavy), np.array(chains)


def score_structure(candidate, reference, units):
    with tempfile.TemporaryDirectory() as tmp:
        ref_file, model_file = [Path(tmp) / n for n in ("native.pdb", "model.pdb")]
        y, native_map, _, _ = canonical_coordinates(reference, units, ref_file)
        x, model_map, atoms, atom_chains = canonical_coordinates(
            candidate, units, model_file
        )
        from .chain_mapping import equivalent_assignment

        assignment = equivalent_assignment(units, x, y)
        if any(a != b for a, b in assignment.items()):
            x = {(assignment[c], i): coord for (c, i), coord in x.items()}
            model_map = {assignment[c]: rows for c, rows in model_map.items()}
            atom_chains = np.array([assignment[c] for c in atom_chains])
            model_file.write_text(
                "\n".join(
                    line[:21] + assignment[line[21]] + line[22:]
                    if line.startswith("ATOM")
                    else line
                    for line in model_file.read_text().splitlines()
                )
                + "\n"
            )
        keys = sorted(y)
        native = np.asarray([y[k] for k in keys])
        model = np.asarray([x.get(k, [np.nan] * 3) for k in keys])
        known = np.isfinite(model[:, 0])
        if known.sum() < 3:
            raise ValueError("Fewer than three corresponding Cα atoms")
        a = model[known] - model[known].mean(axis=0)
        b = native[known] - native[known].mean(axis=0)
        u, _, v = np.linalg.svd(a.T @ b)
        u[:, -1] *= np.linalg.det(u @ v)
        rmsd = np.sqrt(np.mean(np.sum((a @ u @ v - b) ** 2, axis=1)))
        fitted_errors = np.sum((a @ u @ v - b) ** 2, axis=1)
        matched_chains = np.array(
            [k[0] for k, included in zip(keys, known) if included]
        )
        chain_rmsd = {
            chain: float(np.sqrt(fitted_errors[matched_chains == chain].mean()))
            for chain in sorted(set(matched_chains))
        }
        sequences = {c: u for u in units.values() for c in u.chain_names}
        aln = [
            "".join(
                sequences[c].sequence[i - sequences[c].start_res]
                if (c, i) in source
                else "-"
                for c, i in sorted(x.keys() | y.keys())
            )
            for source in (x, y)
        ]
        fit = tm_align(
            np.array([x[k] for k in sorted(x)]),
            native,
            aln[0].replace("-", ""),
            aln[1].replace("-", ""),
            alignment=aln,
        )
        # Cα lDDT with unresolved model neighbors contributing zero.
        neighbors = cKDTree(native).query_pairs(15, output_type="ndarray")
        i, j = neighbors.T
        errors = np.abs(
            np.linalg.norm(native[i] - native[j], axis=1)
            - np.linalg.norm(model[i] - model[j], axis=1)
        )
        lddt = (
            float(np.mean([np.mean(errors < t) for t in (0.5, 1, 2, 4)]))
            if len(i)
            else None
        )

        def contacts(coords, labels):
            pairs = cKDTree(coords).query_pairs(8, output_type="ndarray")
            return {
                (labels[i], labels[j]) for i, j in pairs if labels[i][0] != labels[j][0]
            }

        expected = contacts(native, keys)
        observed = contacts(model[known], [k for k, yes in zip(keys, known) if yes])
        true = len(expected & observed)
        ci, cj = cKDTree(atoms).query_pairs(2, output_type="ndarray").T
        native_structure, model_structure = (
            load_PDB(str(ref_file)),
            load_PDB(str(model_file)),
        )
        chain_map = {c: c for c in model_map if c in native_map}
        interfaces, _ = run_on_all_native_interfaces(
            model_structure, native_structure, chain_map=chain_map, no_align=True
        )
        details = {
            name: {k: float(result[k]) for k in ("DockQ", "iRMSD", "LRMSD", "fnat")}
            for name, result in interfaces.items()
        }
        coverage = {
            c: {
                "subunit": u.name,
                "canonical_length": len(u.sequence),
                "model_residues": len(model_map.get(c, [])),
                "native_residues": len(native_map.get(c, [])),
                "matched": sum(key[0] == c and key in x for key in keys),
            }
            for c, u in sequences.items()
        }
        return dict(
            model_to_reference_chains=assignment,
            global_fit_chain_rmsd=chain_rmsd,
            tm_score_native=float(fit.tm_norm_chain2),
            ca_rmsd_angstrom=float(rmsd),
            ca_lddt=lddt,
            ca_contact_precision=true / len(observed) if observed else None,
            ca_contact_recall=true / len(expected) if expected else None,
            interchain_heavy_atom_clashes=int(
                np.sum(atom_chains[ci] != atom_chains[cj])
            ),
            interfaces=details,
            mean_dockq_observed=float(np.mean([v["DockQ"] for v in details.values()]))
            if details
            else None,
            matched_ca=int(known.sum()),
            completeness=coverage,
            complete=all(
                v["model_residues"] == v["canonical_length"] for v in coverage.values()
            ),
            mapping={
                "columns": ["canonical_position", "author_residue", "insertion_code"],
                "native": native_map,
                "model": model_map,
            },
        )


def report(config, units, results, jobs):
    structures = sorted(
        results.glob("output_clustered_*.pdb"), key=lambda p: int(p.stem.split("_")[-1])
    )
    if not structures:
        raise ValueError("No ranked models to evaluate")
    scores = []
    for pdb in structures:
        metrics = score_structure(pdb, config.experiment.reference_pdb, units)
        scores.append(
            dict(
                file=pdb.name,
                sha256=hashlib.sha256(pdb.read_bytes()).hexdigest(),
                **metrics,
            )
        )
    ranking = json.loads((results / "ranking.json").read_text())
    rank_by_name = {item["file"]: item for item in ranking}
    for model in scores:
        row = rank_by_name[model["file"]]
        model.update(combfold_rank=row["rank"], combfold_score=row["score"])
    from ..assembly.combfold import REVISION
    from ..msa import ROOT

    provenance = {
        "combfold_revision": REVISION,
        "sha256": {
            key: hashlib.sha256(path.read_bytes()).hexdigest()
            for key, path in {
                "orchestration_lock": ROOT / "uv.lock",
                "intel_inference_lock": ROOT / "scripts/intel-requirements.lock",
                "subunits": config.experiment.subunits,
            }.items()
        },
        "predictions": {},
    }
    confidence = {}
    for folder in jobs:
        record = json.loads((folder / "run.json").read_text())
        provenance["predictions"][folder.name] = {
            key: record[key]
            for key in (
                "source_model_count",
                "selected_model",
                "signature",
                "backend",
                "gpu",
                "versions",
                "msa_sha256",
                "weight_sha256",
                "xla_flags",
                "seconds",
                "sampled_peak_vram_bytes",
                "msa_source",
                "command",
            )
            if key in record
        }
        confidence[folder.name] = {}
        for path in sorted(folder.glob("*_scores_rank_*.json")):
            raw = json.loads(path.read_text())
            confidence[folder.name][path.name] = dict(
                mean_plddt=float(np.mean(raw["plddt"])),
                mean_pae=float(np.mean(raw["pae"])),
                ptm=raw["ptm"],
                iptm=raw.get("iptm"),
            )
    result = dict(
        benchmark=config.experiment.name,
        reference_sha256=hashlib.sha256(
            config.experiment.reference_pdb.read_bytes()
        ).hexdigest(),
        provenance=provenance,
        config=config.model_dump(mode="json"),
        ranked=scores,
        subcomplex_confidence=confidence,
    )
    path = config.output.directory / "evaluation.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(path)
    return {
        "report": str(path),
        "ranked": len(scores),
        "complete_models": sum(m["complete"] for m in scores),
    }
