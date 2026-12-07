"""Where things go on a grid: placing round things apart from one another."""

from __future__ import annotations

import math

import numpy as np


def apart(rng, half: float, n: int, radius, spacing: float) -> list:
    """Up to `n` (x, y, radius) within +-`half` of the centre, radii drawn
    from the `radius` range, each kept only if its centre is at least
    `spacing` x (its radius + the other's) from every one kept before it.
    Drawn in batches of 256, at most 40 n tries."""
    placed: list = []
    # the ones kept so far, by square of the floor: only those in the
    # squares round a new one can be too close to it
    side = 2 * spacing * max(radius)
    near: dict = {}
    tries = 0
    while len(placed) < n and tries < 40 * n:
        tries += 256
        batch = np.column_stack(
            [
                rng.uniform(-half, half, 256),
                rng.uniform(-half, half, 256),
                rng.uniform(*radius, 256),
            ]
        ).tolist()
        for x, y, r in batch:
            i, j = int(x // side), int(y // side)
            if any(
                math.hypot(px - x, py - y) < spacing * (pr + r)
                for di in (-1, 0, 1)
                for dj in (-1, 0, 1)
                for px, py, pr in near.get((i + di, j + dj), ())
            ):
                continue
            placed.append((x, y, r))
            near.setdefault((i, j), []).append((x, y, r))
            if len(placed) >= n:
                break
    return placed
