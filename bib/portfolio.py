import math
from collections import deque

import numpy as np
from greenlet import getcurrent, greenlet
from scipy.optimize import minimize

from .transfer import CAP

RACE_SIZE = 16
RACE_QUERIES = 150
ACTIVE = 4
MIN_GAIN = 0.001


def screen(evaluator, proposals, width, gradients):
    ranked = []
    for start in range(0, len(proposals), width):
        batch = proposals[start:start + width]
        rows = evaluator.batch([p.point for p in batch], gradients=gradients)
        ranked.extend((row.rank(), p) for p, row in zip(batch, rows, strict=True) if row.finite)
    return [p for _, p in sorted(ranked, key=lambda item: item[0])]


def select_starts(anchors, pool):
    if not anchors:
        raise ValueError("No finite anchor on this topology")
    anchor = anchors[0]
    seen_points = {anchor.point.tobytes()}
    seen_donors = set()
    distinct = []
    for candidate in pool:
        key = candidate.point.tobytes()
        if candidate.donor == anchor.donor and candidate.rotation == 0:
            continue
        if candidate.donor in seen_donors or key in seen_points:
            continue
        distinct.append(candidate)
        seen_points.add(key)
        seen_donors.add(candidate.donor)
    cut = min(RACE_SIZE - 1, len(distinct))
    return [*distinct[:cut], anchor, *distinct[cut:]][:135]


def calibrate(evaluator, points):
    reference = [evaluator.batch([point], gradients=True)[0] for point in points]
    if any(not row.finite for row in reference):
        raise FloatingPointError("Nonfinite single-point calibration")
    maximum = 1
    for width in (2, 4):
        if len(points) < width:
            break
        for start in range(0, len(points) - width + 1, width):
            rows = evaluator.batch(points[start:start + width], gradients=True)
            passed = True
            for ref, row in zip(reference[start:start + width], rows, strict=True):
                if not row.finite or ref.feasible != row.feasible:
                    raise FloatingPointError("Invalid batched calibration")
                scale = np.maximum(1, np.abs(ref.values))
                error = np.linalg.norm(row.jacobian - ref.jacobian, axis=1)
                passed &= np.all(np.abs(row.values - ref.values) <= 1e-4 * scale)
                passed &= np.all(error <= 1e-4 * np.linalg.norm(ref.jacobian, axis=1))
            if not passed:
                return maximum
        maximum = width
    return maximum


def slsqp(point):
    parent = getcurrent().parent
    previous = None
    row = None

    def at(x):
        nonlocal previous, row
        if not np.array_equal(x, previous):
            previous = x.copy()
            row = parent.switch(previous)
        return row

    minimize(lambda x: at(x).values[1], point, method="SLSQP",
             jac=lambda x: at(x).jacobian[1].copy(), bounds=[(-CAP, CAP)] * len(point),
             constraints=[{"type": "ineq", "fun": lambda x: 1 - at(x).values[2:],
                           "jac": lambda x: -at(x).jacobian[2:].copy()}],
             options={"ftol": 1e-9, "maxiter": 100000})


class Lineage:
    def __init__(self, index, point):
        self.index = index
        self.start = point
        self.best = math.inf
        self.best_point = None
        self.history = [math.inf]
        self.client = None
        self.point = None
        self.restarts = 0
        self.cycle_start = math.inf
        self.finished_normally = False

    def launch(self, point):
        self.cycle_start = self.best
        self.cycle_queries = 0
        self.client = greenlet(slsqp)
        self.point = self.client.switch(point)
        self.finished_normally = False

    def deliver(self, row):
        if row.feasible and row.loss < self.best:
            self.best, self.best_point = row.loss, self.point.copy()
        self.history.append(self.best)
        self.cycle_queries += 1
        if not row.finite or self.cycle_queries >= 100000:
            self.close()
        else:
            self.point = self.client.switch(row)
            self.finished_normally = self.client.dead

    def stalled(self, incumbent):
        window = 600 if self is incumbent else 100
        if len(self.history) <= max(300, window):
            return False
        return not math.isfinite(self.best) or self.history[-window - 1] - self.best <= MIN_GAIN

    def restart(self, seed, branch_id):
        point = self.best_point.copy()
        if self.restarts and self.cycle_start - self.best <= MIN_GAIN:
            rng = np.random.default_rng(np.random.SeedSequence([seed, branch_id]))
            point += rng.normal(0, 1e-3, len(point))
        self.index = branch_id
        self.restarts += 1
        point = np.clip(point, -CAP, CAP)
        self.launch(point)
        return point

    def close(self):
        if self.client is not None and not self.client.dead:
            self.client.throw()
        self.point = None


def race_and_refine(evaluator, starts, ranked_pool, width, seed):
    roots = [Lineage(i, p.point) for i, p in enumerate(starts)]
    first = roots[:RACE_SIZE]
    used = {root.start.tobytes() for root in roots}
    next_id = len(roots)
    incumbent = None
    best = math.inf
    cursor = 0

    def advance(ready):
        nonlocal cursor, incumbent, best
        ready.sort(key=lambda root: (root.index - cursor) % next_id)
        count = max(n for n in (1, 2, 4) if n <= min(width, len(ready)))
        batch = ready[:count]
        cursor = (batch[-1].index + 1) % next_id
        rows = evaluator.batch([root.point for root in batch], gradients=True)
        for root, row in zip(batch, rows, strict=True):
            root.deliver(row)
            if root.best < best:
                incumbent, best = root, root.best

    def restart(root):
        nonlocal next_id
        used.add(root.restart(seed, next_id).tobytes())
        next_id += 1

    try:
        for root in first:
            root.launch(root.start)
        while ready := [root for root in first if root.point is not None and root.cycle_queries < RACE_QUERIES]:
            advance(ready)

        ranked = sorted(first, key=lambda root: (root.best, root.index))
        waiting = deque(root for root in ranked if root.point is not None)
        waiting.extend(roots[len(first):])
        active = []
        if incumbent is not None and incumbent.finished_normally:
            restart(incumbent)
            active.append(incumbent)

        late = iter(ranked_pool)
        while True:
            evaluator.check_budget()
            for root in sorted(active.copy(), key=lambda root: root.index):
                if root.stalled(incumbent):
                    root.close()
                    active.remove(root)
                elif root.point is None:
                    if root is incumbent and root.finished_normally:
                        restart(root)
                    else:
                        active.remove(root)
            if not active and not waiting:
                for proposal in late:
                    key = proposal.point.tobytes()
                    if key not in used:
                        used.add(key)
                        root = Lineage(next_id, proposal.point)
                        next_id += 1
                        roots.append(root)
                        waiting.append(root)
            while len(active) < ACTIVE and waiting:
                root = waiting.popleft()
                if root.client is None:
                    root.launch(root.start)
                active.append(root)
            if not active:
                break
            advance(active.copy())
    finally:
        for root in roots:
            root.close()
