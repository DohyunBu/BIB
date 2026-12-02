import argparse
import gzip
import json
import os
import tempfile
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
DEFAULT_BANK = ASSETS / "design_bank.json.gz"
LOSS_CUTOFF = 0.2


def load_bank(path=DEFAULT_BANK):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def new_output(value):
    path = Path(value)
    if path.exists():
        raise argparse.ArgumentTypeError(f"{path} already exists. Choose a new output path.")
    return path


def write_new(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(payload)
        os.link(temporary, path)
    finally:
        temporary.unlink()


def save_bank(path, designs):
    payload = json.dumps(designs, separators=(",", ":"), allow_nan=False).encode()
    write_new(path, gzip.compress(payload, mtime=0))


def write_json(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    write_new(path, payload.encode())
