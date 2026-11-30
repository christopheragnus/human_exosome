"""Choose connected groups from pair predictions using confidence and pose disagreement."""

from itertools import combinations
import networkx as nx
import numpy as np
from scipy.spatial.transform import Rotation


def group_candidates(rows, units, max_length, limit, max_size=4):
    edges = {}
    for row in rows:
        if row["scores"]["iptm"] is None:
            continue
        key = tuple(s.rsplit("_", 1)[0] for s in row["pair"].split("_plus_"))
        if key[0] != key[1]:
            edges.setdefault(key, []).append(row)
    graph = nx.Graph()
    for (a, b), samples in edges.items():
        strength = np.array([r["scores"]["authors_pae"] / 100 for r in samples])
        best = samples[np.argmax(strength)]

        def pose(row):
            angles = np.fromstring(row["transforms"]["upstream"], sep=" ")[:3]
            angles[1] *= -1
            return Rotation.from_euler("xyz", angles)

        spread = np.mean(
            [(pose(best).inv() * pose(r)).magnitude() / np.pi for r in samples]
        )
        graph.add_edge(
            a,
            b,
            strength=float(max(strength)),
            uncertainty=float(spread + np.std(strength)),
        )
    groups = []
    for n in range(3, max_size + 1):
        for names in combinations(sorted(graph), n):
            if sum(len(units[k].sequence) for k in names) > max_length:
                continue
            sub = graph.subgraph(names)
            if not nx.is_connected(sub):
                continue
            tree = nx.maximum_spanning_tree(sub, weight="strength")
            strength = np.mean([e["strength"] for _, _, e in tree.edges(data=True)])
            uncertainty = np.mean(
                [e["uncertainty"] for _, _, e in tree.edges(data=True)]
            )
            groups.append(
                dict(
                    names=names,
                    score=float(strength * (1 + uncertainty)),
                    strength=float(strength),
                    uncertainty=float(uncertainty),
                )
            )
    return sorted(groups, key=lambda x: (-x["score"], x["names"]))[:limit]
