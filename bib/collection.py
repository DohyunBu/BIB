import csv
import hashlib

import h5py
import numpy as np
from dfbench.problems.uifo import topology_from_string
from differometor.setups import constrain_inter_grid_cell_spaces, uifo

from .bank import ASSETS, LOSS_CUTOFF
from .inference import make_objective, solve

CORPUS_SHA256 = "149f6aac17aff2e33750b4e1b6cebd3cef1c39d47ae49a3a7ed77315cb7838a7"
PROPERTIES = ("reflectivity", "tuning", "db", "angle", "power", "mass", "length")


def public_designs(dataset):
    with open(dataset, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CORPUS_SHA256:
            raise ValueError("The training split belongs to the original Differometor-30k dataset")
    ranked = []
    with h5py.File(dataset, "r") as source:
        with (ASSETS / "train_ranges.csv").open() as stream:
            for interval in csv.DictReader(stream):
                start, stop = int(interval["start"]), int(interval["stop"])
                for index, row in enumerate(source["entries"][start:stop], start):
                    loss = float(row["loss"])
                    if np.isfinite(loss) and loss < LOSS_CUTOFF:
                        ranked.append((loss, row["topology_string"].decode(), index,
                                       int(row["param_offset"]), int(row["param_length"])))
        designs = []
        seen = set()
        for loss, topology, index, offset, length in sorted(ranked):
            if topology in seen:
                continue
            seen.add(topology)
            centers, boundaries = topology_from_string(topology, 3)
            setup, _ = uifo(size=3, mode="space_modulation", random=True, centers=centers, boundaries=boundaries)
            pairs = constrain_inter_grid_cell_spaces(setup.parameters, PROPERTIES)
            if len(pairs) != length:
                raise ValueError(f"Parameter count differs for public design {index}")
            design = {"entry_index": index, "topology": topology, "saved_loss": loss,
                      "optimization_pairs": pairs, "physical_params": source["bounded_params"][offset:offset + length].tolist(),
                      "source": "corpus"}
            if len(designs) < 8:
                design["anchor"] = True
            designs.append(design)
    return designs


def one_cell(parent, cell, component):
    interior, boundary = parent.split("-")
    if cell not in range(1, 10) or len(component) != 1 or component not in "ABCDEFGH":
        raise ValueError("Choose an interior cell from 1 to 9 and a component from A to H")
    if interior[cell - 1] == component:
        raise ValueError("The new component must differ from its parent")
    return f"{interior[:cell - 1]}{component}{interior[cell:]}-{boundary}"


def collect(bank, *, topology=None, topology_seed=None, parent=None, cell=None, component=None, seconds=900, seed=42):
    source = "fresh" if topology_seed is not None else "specified"
    if parent is not None:
        parent_design = next((row for row in bank if row["entry_index"] == parent), None)
        if parent_design is None:
            raise ValueError(f"Parent design {parent} is absent from the input bank")
        topology = one_cell(parent_design["topology"], cell, component)
        source = "one_cell"
    objective = make_objective(topology=topology, topology_seed=topology_seed, seconds=seconds)
    result = solve(objective, bank, seed)
    loss = result["best_feasible_loss"]
    existing = {row["topology"] for row in bank}
    if loss is None or loss >= LOSS_CUTOFF:
        return bank, result, "No feasible design below the loss cutoff"
    if result["topology"] in existing:
        return bank, result, "Topology already represented"
    design = {"entry_index": max(row["entry_index"] for row in bank) + 1,
              "topology": result["topology"], "saved_loss": loss,
              "optimization_pairs": objective.optimization_pairs, "physical_params": result["physical_params"],
              "source": source, "seed": seed}
    if topology_seed is not None:
        design["topology_seed"] = topology_seed
    if parent is not None:
        design["parent_entry"] = parent
    return [*bank, design], result, f"Accepted design {design['entry_index']}"
