import argparse

from bib.bank import DEFAULT_BANK, new_output, write_json
from bib.inference import make_objective, solve


def main():
    parser = argparse.ArgumentParser(description="Solve one 3×3 UIFO topology with BIB.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--topology")
    target.add_argument("--topology-seed", type=int)
    parser.add_argument("--bank", default=DEFAULT_BANK)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=float, default=14400)
    parser.add_argument("--output", type=new_output, required=True)
    args = parser.parse_args()
    objective = make_objective(topology=args.topology, topology_seed=args.topology_seed, seconds=args.seconds)
    result = solve(objective, args.bank, args.seed)
    write_json(args.output, result)
    print(f"Best feasible loss: {result['best_feasible_loss']} ({result['evaluations']} evaluations)")


if __name__ == "__main__":
    main()
