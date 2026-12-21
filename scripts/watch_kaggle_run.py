from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time


def run_kaggle(kaggle_exe: str, args: list[str]) -> tuple[int, str]:
    proc = subprocess.run([kaggle_exe, *args], capture_output=True, text=True)
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode, out


def main() -> None:
    p = argparse.ArgumentParser(description="Watch a Kaggle kernel and auto-download outputs on completion.")
    p.add_argument("--slug", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--interval", type=int, default=45)
    p.add_argument("--kaggle-exe", default=str(Path(sys.executable).parent / "kaggle.exe"))
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_status = None

    while True:
        ts = datetime.now().strftime("%H:%M:%S")
        _, status_text = run_kaggle(args.kaggle_exe, ["kernels", "status", args.slug])
        if status_text != last_status:
            print(f"[{ts}] {status_text}", flush=True)
            last_status = status_text

        upper = status_text.upper()
        if "COMPLETE" in upper:
            print(f"[{ts}] Kaggle kernel COMPLETED! Downloading artifacts to {out_dir}...", flush=True)
            rc_dl, dl_out = run_kaggle(args.kaggle_exe, ["kernels", "output", args.slug, "-p", str(out_dir)])
            print(dl_out, flush=True)
            sys.exit(rc_dl)
        if "ERROR" in upper or "CANCEL" in upper:
            print(f"[{ts}] Kaggle kernel ended with failure state. Downloading log to {out_dir}...", flush=True)
            run_kaggle(args.kaggle_exe, ["kernels", "output", args.slug, "-p", str(out_dir)])
            sys.exit(2)

        time.sleep(max(15, args.interval))


if __name__ == "__main__":
    main()