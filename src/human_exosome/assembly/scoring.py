"""Score matched prediction chains. Chain indices address the original PAE matrix."""

import numpy as np
from scipy.spatial.distance import cdist


def pae_score(mean_pae):
    if not np.isfinite(mean_pae) or mean_pae < 0:
        raise ValueError("PAE must be finite and nonnegative")
    return max(1.0, 100.0 - mean_pae**2 / 4.0)


def confidence_scores(scores, coords, a, b, num_chains):
    d = cdist(coords[a], coords[b])
    i, j = np.nonzero(d < 8)
    if not len(i):
        raise ValueError("Candidate transformation has no interface")
    pae, plddt = scores["pae"], scores["plddt"]
    ia, ib = a[np.unique(i)], b[np.unique(j)]

    def between(left, right):
        return (pae[np.ix_(left, right)].mean() + pae[np.ix_(right, left)].mean()) / 2

    inter = between(a, b)
    intra_a, intra_b = pae[np.ix_(a, a)].mean(), pae[np.ix_(b, b)].mean()
    interface = between(ia, ib)
    conf = np.mean(plddt[np.r_[ia, ib]])
    # A contact-weighted pDockQ2-inspired descriptor, without a fitted calibration.
    local_pae = (pae[a[i], b[j]] + pae[b[j], a[i]]) / 2
    return dict(
        plddt=float(conf),
        inter_pae=pae_score(inter),
        authors_pae=pae_score((inter + intra_a + intra_b) / 3),
        interface_pae=pae_score(interface),
        combined=(pae_score(interface) + conf) / 2,
        pdockq2_inspired=conf * np.mean(1 / (1 + (local_pae / 10) ** 2)),
        iptm=100 * float(scores["iptm"]) if num_chains == 2 else None,
    )
