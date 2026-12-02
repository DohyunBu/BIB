import argparse

from bib.bank import DEFAULT_BANK, new_output, load_bank, save_bank
from bib.collection import collect, public_designs


def main():
    parser = argparse.ArgumentParser(description="Build or extend a UIFO design bank.")
    commands = parser.add_subparsers(dest="command", required=True)
    corpus = commands.add_parser("corpus", help="Curate the public training designs")
    corpus.add_argument("--dataset", required=True)
    corpus.add_argument("--train-ranges", help="Optional CSV of zero-based, half-open entry ranges (start,stop)")
    corpus.add_argument("--output", type=new_output, required=True)
    extend = commands.add_parser("extend", help="Generate or specify one topology and solve it")
    extend.add_argument("--bank", default=DEFAULT_BANK)
    target = extend.add_mutually_exclusive_group(required=True)
    target.add_argument("--topology")
    target.add_argument("--topology-seed", type=int)
    target.add_argument("--parent", type=int)
    extend.add_argument("--cell", type=int)
    extend.add_argument("--component")
    extend.add_argument("--seed", type=int, default=42)
    extend.add_argument("--seconds", type=float, default=900)
    extend.add_argument("--output", type=new_output, required=True)
    args = parser.parse_args()
    if args.command == "corpus":
        bank = public_designs(args.dataset, args.train_ranges)
    else:
        if args.parent is None and (args.cell is not None or args.component is not None):
            parser.error("--cell and --component require --parent")
        if args.parent is not None and (args.cell is None or args.component is None):
            parser.error("--parent requires --cell and --component")
        bank, result, decision = collect(load_bank(args.bank), topology=args.topology, topology_seed=args.topology_seed,
                                         parent=args.parent, cell=args.cell, component=args.component,
                                         seconds=args.seconds, seed=args.seed)
        print(f"{decision}. Best feasible loss: {result['best_feasible_loss']}")
    save_bank(args.output, bank)
    print(f"Saved {len(bank)} designs to {args.output}")


if __name__ == "__main__":
    main()
