"""Rigid fits in column-vector convention; serialize in CombFold's Euler convention."""

import numpy as np
from scipy.spatial.transform import Rotation


def fit(moving, fixed, moving_conf, fixed_conf, method):
    if moving.shape != fixed.shape or len(moving) < 3:
        raise ValueError("At least three paired Cα coordinates are required")
    confidence = np.minimum(moving_conf, fixed_conf)
    if method == "all":
        weights = np.ones(len(moving))
    elif method == "weighted":
        weights = confidence / 100
    elif method == "high":
        weights = confidence > 80
        if weights.sum() < max(3, (len(weights) + 1) // 2):
            weights = np.zeros(len(moving))
            weights[
                np.argsort(-confidence, kind="stable")[
                    : max(3, (len(weights) + 1) // 2)
                ]
            ] = 1
    else:
        raise ValueError(f"Unknown alignment {method}")
    origin = np.average(moving, axis=0, weights=weights)
    target = np.average(fixed, axis=0, weights=weights)
    cov = ((moving - origin) * weights[:, None]).T @ (fixed - target)
    u, s, v = np.linalg.svd(cov)
    if s[1] < 1e-9:
        raise ValueError("Underdetermined rigid fit")
    u[:, -1] *= np.linalg.det(u @ v)
    R = (u @ v).T
    t = target - R @ origin
    return R, t


def relative_transform(first, second):
    # Both representative chains were fitted into the same predicted complex.
    r1, t1 = first
    r2, t2 = second
    rotation = r1.T @ r2
    angles = Rotation.from_matrix(rotation).as_euler("xyz")
    angles[1] *= -1
    return np.r_[angles, r1.T @ (t2 - t1)]
