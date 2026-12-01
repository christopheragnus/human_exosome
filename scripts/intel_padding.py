"""Residue-axis schema of the pinned ColabFold multimer feature dictionary."""

import numpy as np

AXES = {
    **dict.fromkeys(
        (
            "aatype",
            "residue_index",
            "asym_id",
            "sym_id",
            "entity_id",
            "deletion_mean",
            "all_atom_mask",
            "all_atom_positions",
            "entity_mask",
            "seq_mask",
        ),
        0,
    ),
    **dict.fromkeys(
        (
            "msa",
            "template_all_atom_positions",
            "template_all_atom_mask",
            "template_aatype",
            "deletion_matrix",
            "bert_mask",
            "msa_mask",
        ),
        1,
    ),
}
OTHER = {
    "seq_length",
    "num_alignments",
    "assembly_num_chains",
    "num_templates",
    "cluster_bias_mask",
}


def pad_features(features, target):
    length = len(features["aatype"])
    if target < length or set(features) - AXES.keys() - OTHER:
        raise ValueError("Unsupported multimer padding shape or feature")
    result = dict(features)
    for name, axis in AXES.items():
        if name not in features:
            continue
        value = features[name]
        if value.shape[axis] != length:
            raise ValueError(f"Unexpected residue dimension for {name}")
        widths = [(0, 0)] * value.ndim
        widths[axis] = (0, target - length)
        result[name] = np.pad(value, widths)
    return result


def trim_result(tree, length, padded):
    # This hook is limited to the >256-residue multimer trials, with default
    # confidence heads and no saved representations or trajectories.
    if isinstance(tree, dict):
        return {key: trim_result(v, length, padded) for key, v in tree.items()}
    if hasattr(tree, "shape") and padded in tree.shape:
        return tree[
            tuple(slice(0, length) if n == padded else slice(None) for n in tree.shape)
        ]
    return tree
