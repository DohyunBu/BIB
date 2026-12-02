import time

import jax
import jax.numpy as jnp
import numpy as np
from dfbench import Objective, OptimizationAlgorithm
from dfbench.core.algorithm import AlgorithmType
from dfbench.problems import UIFOProblem
from threadpoolctl import threadpool_limits

from .bank import DEFAULT_BANK, load_bank
from .physics import BudgetReached, Evaluator
from .portfolio import RACE_SIZE, calibrate, race_and_refine, screen, select_starts
from .transfer import make_proposals


def inverse_sigmoid(unit):
    unit = jnp.clip(unit, 1e-7, 1 - 1e-7)
    return jnp.log(unit / (1 - unit))


def make_objective(*, topology=None, topology_seed=None, seconds=14400):
    if (topology is None) == (topology_seed is None):
        raise ValueError("Provide one topology string or one topology seed")
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("The time budget must be positive and finite")
    jax.config.update("jax_enable_x64", True)
    problem = UIFOProblem(size=3, topology=topology, topology_seed=topology_seed, n_frequencies=50)
    return Objective(problem, max_time=seconds, verbose=0, save_params_history=False)


def solve(objective, bank, seed=42):
    solver = BIB(bank)
    solver.optimize(objective, random_seed=seed)
    return solver.result


class BIB(OptimizationAlgorithm):
    algorithm_str = "bib"
    algorithm_type = AlgorithmType.GRADIENT_BASED

    def __init__(self, bank=DEFAULT_BANK):
        self.bank = bank
        self.result = None

    def optimize(self, objective, init_params=None, random_seed=None):
        if init_params is not None:
            raise ValueError("BIB generates its starts from the design bank")
        jax.config.update("jax_enable_x64", True)
        seed, _ = self.prepare(objective, unbounded=True, random_seed=random_seed)
        objective.set_space_mode(True, unit_mapping=jax.nn.sigmoid, inverse_unit_mapping=inverse_sigmoid)
        started = time.monotonic()
        objective.start_logging()
        evaluator = Evaluator(objective, started)
        phase = "initialize"
        reason = "portfolio exhausted"
        try:
            bank = self.bank if isinstance(self.bank, list) else load_bank(self.bank)
            anchors, proposals = make_proposals(objective, bank)
            anchors = screen(evaluator, anchors, width=1, gradients=True)
            pool = screen(evaluator, proposals, width=4, gradients=False)
            starts = select_starts(anchors, pool)
            phase = "calibrate"
            width = calibrate(evaluator, [p.point for p in starts[:RACE_SIZE]])
            phase = "race and refine"
            with threadpool_limits(limits=1, user_api="blas"):
                race_and_refine(evaluator, starts, pool, width, seed)
        except BudgetReached:
            reason = "budget reached"

        physical = None
        if evaluator.best_point is not None:
            low, high = np.asarray(objective.bounds)
            physical = (low + (high - low) * np.asarray(jax.nn.sigmoid(evaluator.best_point))).tolist()
        self.result = {
            "topology": objective.problem_spec["params"]["topology"],
            "seed": int(seed),
            "evaluations": int(objective.eval_count),
            "elapsed_seconds": time.monotonic() - started,
            "last_phase": phase,
            "stop_reason": reason,
            "best_feasible_loss": None if physical is None else evaluator.best_loss,
            "physical_params": physical,
        }
