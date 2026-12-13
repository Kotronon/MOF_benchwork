#!/usr/bin/env python3
"""Run the prepared rigid MOF-5/CO2 FLAMES control input."""

from __future__ import annotations

from pathlib import Path
import sys

from run_module_d_mil53_flames_umof import main

CONFIG = (Path(__file__).resolve().parents[1]
          / "input_json_files/module_d_mof5_control/flames_mh_rigid.json")

if __name__ == "__main__":
    sys.argv.insert(1, str(CONFIG))
    raise SystemExit(main())
