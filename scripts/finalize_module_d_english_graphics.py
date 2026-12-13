#!/usr/bin/env python3
"""Regenerate the coupled Module D figure in English after its worker exits."""

import argparse
from pathlib import Path
import time

from run_module_d_coupled import DEFAULT_DIR, read_json, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    directory = args.directory.resolve()
    while True:
        state = read_json(directory / "status.json", {})
        if state.get("status") in ("completed", "failed"):
            break
        time.sleep(20)
    summary = write_report(directory)
    print(f"English figure finalized: {directory / 'coupled_trajectories.png'}", flush=True)
    print(f"Scientific status: {summary['status']}", flush=True)


if __name__ == "__main__":
    main()
