"""Validate the public evidence and optionally restore the historical inputs."""

import argparse
import csv
import hashlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

BUNDLE = Path(__file__).resolve().parent / "artifacts"


def check_hashes():
    for line in (BUNDLE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        if hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {name}")


def historical_csv(path):
    """Read the original local table when available, or the portable copy."""
    if path.is_file():
        return path.open(newline="")
    check_hashes()
    with ZipFile(BUNDLE / "inputs.zip") as archive:
        return io.StringIO(archive.read(path.as_posix()).decode(), newline="")


def restore(name, directory):
    """Never replace existing files or extract outside the target directory."""
    root = directory.resolve()
    with ZipFile(BUNDLE / name) as z:
        for member in z.namelist():
            dest = (root / member).resolve()
            if not dest.is_relative_to(root):
                raise ValueError(member)
            data = z.read(member)
            if dest.exists():
                if dest.read_bytes() != data:
                    raise FileExistsError(f"Different local artifact: {dest}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(data)


def csv_rows(name):
    with (BUNDLE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def metrics():
    sessions = csv_rows("sessions.csv")
    retention = csv_rows("retention.csv")
    transfer = csv_rows("transfer.csv")
    if (len(sessions), len(retention), len(transfer)) != (792, 5400, 540):
        raise ValueError("Unexpected published sample sizes")
    print(f"{len(sessions)} sessions, {sum(int(r['actions']) for r in sessions)} actions")
    for row in csv_rows("dynamic.csv"):
        method = row["method"]
        group = [s for s in sessions if s["method"] == method]
        success = mean(int(s["goals"]) / int(s["completed"]) for s in group)
        if abs(success - float(row["success"])) > 1e-12:
            raise ValueError(f"Inconsistent aggregate: {method}")
        validation = [float(r["accuracy"]) for r in retention if r["dataset"] == "validation"
                      and r["method"] == method and r["budget"] == "400"]
        score = f"{mean(validation):.2%}" if validation else "n/a"
        print(f"{method:10} live success {success:7.2%}   validation {score}")
    for method in ("uniform", "anchor"):
        matched = [r for r in transfer if r["method"] == method]
        print(method, "A corrections acquired / lost",
              *(sum(int(r[k]) for r in matched) for k in ("acquired", "lost_acquired")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true", help="Restore five original experiment inputs")
    parser.add_argument("--demo", action="store_true", help="Verify the replay in a temporary directory")
    args = parser.parse_args()
    check_hashes()
    metrics()
    if args.restore:
        restore("inputs.zip", BUNDLE.parent)
    if args.demo:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ("inputs.zip", "replay.zip"):
                restore(name, directory)
            (directory / "demo.html").write_bytes((BUNDLE.parent / "demo.html").read_bytes())
            subprocess.run([sys.executable, "-B", str(BUNDLE.parent / "build_demo.py"), "--check"],
                           cwd=directory, check=True)


if __name__ == "__main__":
    main()
