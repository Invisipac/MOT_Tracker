"""Assignment step: solve the track <-> detection matching problem.

Given a cost matrix C[i, j] = 1 - IoU(predicted box of track i, detection j),
find the one-to-one matching of minimum total cost. This is the classic linear
assignment problem; ``scipy.optimize.linear_sum_assignment`` solves it exactly
in O(n^3) (a shortest-augmenting-path variant of the Hungarian method).

Pairs whose cost exceeds ``max_cost`` are rejected *after* solving
(thresholded assignment). Costs above the threshold are first clipped to just
above it, so one impossible pair cannot distort the global optimum.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def associate(cost: np.ndarray, max_cost: float
              ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Returns (matches, unmatched_rows, unmatched_cols)."""
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    clipped = np.where(cost > max_cost, max_cost + 1e-5, cost)
    rows, cols = linear_sum_assignment(clipped)

    matches, matched_r, matched_c = [], set(), set()
    for r, c in zip(rows, cols):
        if cost[r, c] <= max_cost:
            matches.append((int(r), int(c)))
            matched_r.add(r)
            matched_c.add(c)
    unmatched_rows = [r for r in range(n_rows) if r not in matched_r]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_c]
    return matches, unmatched_rows, unmatched_cols
