import math
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class BudgetReached(Exception):
    pass


class Evaluation(NamedTuple):
    loss: float
    penalty: float
    feasible: bool
    values: np.ndarray
    jacobian: np.ndarray | None
    finite: bool

    def rank(self):
        if self.feasible:
            return (0, self.loss, self.loss)
        return (1, self.penalty, self.loss)


class Evaluator:
    def __init__(self, objective, started):
        self.objective = objective
        self.deadline = math.inf if objective.max_time is None else started + objective.max_time
        self.best_loss = math.inf
        self.best_point = None
        raw = objective.value_function_aux()
        thresholds = objective.power_thresholds
        groups = ("hard", "soft", "detector")

        def evaluate(point):
            whole, aux = raw(point)
            ratios = [jnp.max(aux["power_values"][g], initial=0.0) / thresholds[g] for g in groups]
            values = jnp.stack([whole, aux["sensitivity_loss"], *ratios])
            return values, (values, whole, aux)

        self.derivatives = jax.jit(jax.vmap(jax.jacrev(evaluate, has_aux=True)))

    def check_budget(self, width=1):
        obj = self.objective
        if time.monotonic() >= self.deadline or obj.budget_exceeded:
            raise BudgetReached
        if obj.max_evals is not None and obj.eval_count + width > obj.max_evals:
            raise BudgetReached

    def batch(self, points, *, gradients):
        obj = self.objective
        width = len(points)
        self.check_budget(width)
        before = obj.eval_count
        batch = jnp.asarray(points, dtype=jnp.float64)
        if gradients:
            jac, (values, losses, aux) = jax.block_until_ready(self.derivatives(batch))
            obj.log_evaluation(params=batch, loss=losses, grad=jac[:, 0], aux=aux)
            matrices = np.asarray(jac)
        else:
            losses, aux = jax.block_until_ready(obj.vmap_value_aux(batch))
            values = np.stack([losses, aux["sensitivity_loss"]], axis=1)
            matrices = [None] * width
        if time.monotonic() >= self.deadline or (obj.max_time is not None and obj.time_elapsed >= obj.max_time):
            raise BudgetReached
        if obj.eval_count != before + width:
            raise RuntimeError("The Objective did not record the complete batch")
        valid = np.ones(width, dtype=bool)
        for powers in aux["power_values"].values():
            valid &= np.isfinite(np.asarray(powers)).reshape(width, -1).all(axis=1)
        rows = []
        for point, vector, matrix, penalty, feasible, finite in zip(
            points, np.asarray(values), matrices, np.asarray(aux["penalty"]),
            np.asarray(aux["is_feasible"]), valid, strict=True
        ):
            loss = float(vector[0])
            if feasible and np.isfinite(loss) and loss < self.best_loss:
                self.best_loss, self.best_point = loss, np.array(point, copy=True)
            finite = finite and np.isfinite(vector).all() and np.isfinite(penalty)
            if gradients:
                finite = finite and np.isfinite(matrix).all()
            rows.append(Evaluation(loss, float(penalty), bool(feasible), vector, matrix, bool(finite)))
        return rows
