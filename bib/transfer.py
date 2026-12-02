import math
import re
from functools import lru_cache
from typing import NamedTuple

import numpy as np

CAP = 24.0
ROLES = {"ml": "mt", "mt": "mr", "mr": "mb", "mb": "ml"}
COMPONENT = re.compile(r"(center|boundary|ml|mr|mt|mb|m)(\d)(\d)(sus|bhbs)?")


class Proposal(NamedTuple):
    donor: int | None
    rotation: int
    point: np.ndarray


def members(pair):
    if len(pair) == 2 and all(isinstance(item, str) for item in pair):
        return [tuple(pair)]
    return [key for item in pair for key in members(item)]


@lru_cache(maxsize=8192)
def rotate(name, turns):
    if turns == 0:
        return name
    atoms = []
    for atom in name.split("_"):
        match = COMPONENT.fullmatch(atom)
        if match is None:
            raise ValueError(f"Unknown 3×3 UIFO component {atom!r}")
        role, x, y, suffix = match.groups()
        atoms.append(f"{ROLES.get(role, role)}{y}{4 - int(x)}{suffix or ''}")
    return rotate("_".join(atoms), turns - 1)


def logits(physical, bounds):
    low, high = bounds
    eps = 1 / (1 + math.exp(CAP))
    unit = np.clip((physical - low) / (high - low), eps, 1 - eps)
    return np.clip(np.log(unit) - np.log1p(-unit), -CAP, CAP)


def transfer(design, turns, groups, bounds, fallback, anchor=False):
    table = {}
    conflicts = set()
    for pair, value in zip(design["optimization_pairs"], design["physical_params"], strict=True):
        for component, prop in members(pair):
            name = rotate(component, turns)
            key = name, prop
            if anchor and key in table and table[key] != value:
                conflicts.add(key)
            table[key] = value
            if not anchor and "_" in name:
                left, right = name.split("_")
                table[(right + "_" + left, prop)] = value

    physical = np.zeros(len(groups))
    mapped = np.zeros(len(groups), dtype=bool)
    for i, keys in enumerate(groups):
        value = table.get(keys[0])
        if value is not None and all(key not in conflicts and table.get(key) == value for key in keys):
            mapped[i] = True
            physical[i] = value
    bounded = np.clip(physical, bounds[0], bounds[1])
    return np.where(mapped, logits(bounded, bounds), fallback)


def make_proposals(objective, bank):
    bounds = np.asarray(objective.bounds)
    groups = [members(pair) for pair in objective.optimization_pairs]
    target = objective.problem_spec["params"]["topology"]
    if len(target.split("-")[0]) != 9:
        raise ValueError("The released design bank uses 3×3 UIFO topologies")

    def distance(design):
        hamming = sum(a != b for a, b in zip(design["topology"], target, strict=True))
        return hamming, str(design["entry_index"])

    def random_point():
        return logits(np.asarray(objective.random_params_bounded()).reshape(-1), bounds)

    anchor_designs = sorted((row for row in bank if row.get("anchor")), key=distance)
    anchors = [Proposal(row["entry_index"], 0, transfer(row, 0, groups, bounds, random_point(), anchor=True))
               for row in anchor_designs]
    anchors.append(Proposal(None, 0, random_point()))
    fallback = np.random.default_rng(20261013).uniform(-2, 2, len(groups))
    pool = [Proposal(row["entry_index"], turn, transfer(row, turn, groups, bounds, fallback))
            for row in bank for turn in range(4)]
    return anchors, pool
