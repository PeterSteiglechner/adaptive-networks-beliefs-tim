"""Check (and optionally repair) simulation file names against the parameters stored in the CSVs.

For each `sim_*.csv` in a folder and its `detailed/` subfolder, the name is rebuilt with `anb.io.legacy_filename` from
the parameters in the file's first data row and compared with the actual name. Dry run by default: nothing is changed.
`--rename` renames the CSV and its `.npz` together, and refuses (touching neither) when a target exists.

    python -m anb.repair_names <folder>              # report mismatches and the renames planned
    python -m anb.repair_names <folder> --rename     # do them

What the CSV carries: the nine legacy parameters (`link_prob` … `seed`) and, for an adaptive run, the adaptive-network
parameters (`phi` … `cost`); the number of beliefs `M` is the count of belief columns in the header. `lam`, `n_events`,
`N` and `tau` are not in the CSV (legacy writes them only into the name), so they are kept from the name. Only the
fields stored in the file can be corrected; everything else in the name is kept as it is.
"""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from anb.io import ADAPTIVE_DEFAULTS, LEGACY_PARAM_COLUMNS, is_detailed, legacy_filename, parse_filename

_FLOATS = ("link_prob", "init_w", "beta", "rho", "eps", "mu", "phi", "d", "sigma", "q", "w_min", "floor", "cost")
_BOOLS = ("fixedBNat100", "null")


@dataclass(frozen=True)
class Finding:
    """A file whose name needs attention. `status`: `mismatch` (name differs from the one rebuilt from the file),
    `unparseable` (not a simulation file name) or `unreadable` (empty or missing parameters). `expected` is the
    correct CSV path (mismatch only); `refused` says why a rename cannot be done (a target exists, or two files want
    one name), else `None`."""

    path: Path
    status: str
    expected: Path | None = None
    detail: str = ""
    refused: str | None = None


def _convert(key: str, text: str):
    if key in _FLOATS:
        return float(text)
    if key in _BOOLS:
        return text == "True"
    if key == "seed":
        return int(float(text))
    if key == "ext_strength":
        v = float(text)
        return int(v) if v.is_integer() else v
    if key == "K":
        return int(float(text))
    if key == "tolerance":
        return None if text == "" or text == "nan" else float(text)
    if key == "rewire_until":
        return None if float(text) < 0 else int(float(text))
    return text  # budget, discovery


def stored_parameters(csv_path) -> dict:
    """The parameters in a CSV's header and first data row (`M` too). Reads two lines only. `ValueError` if the file
    is empty or lacks the legacy parameter columns."""
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        row = next(reader, None)
    if not header or not row or len(row) != len(header):
        raise ValueError("no data row")
    values = dict(zip(header, row))
    missing = [k for k in LEGACY_PARAM_COLUMNS if k not in values]
    if missing:
        raise ValueError(f"no parameter columns: {', '.join(missing)}")
    params = {k: _convert(k, values[k]) for k in (*LEGACY_PARAM_COLUMNS, *ADAPTIVE_DEFAULTS) if k in values}
    params["M"] = sum(h.isdigit() for h in header)
    return params


def expected_path(csv_path) -> Path:
    """The path `csv_path` should have, from the parameters stored in it. `ValueError` if the name does not parse or the
    file cannot be read."""
    csv_path = Path(csv_path)
    cell, _ = parse_filename(csv_path)  # lam, n_events, N, tau (name-only) come from here
    stored = stored_parameters(csv_path)
    params = {k: cell[k] for k in ("lam", "n_events", "N", "tau")} | stored
    detail = is_detailed(csv_path)
    name = Path(legacy_filename(params, detail)).name + ("_detailed" if detail else "")
    return csv_path.parent / f"{name}.csv"


def _csv_files(folder: Path):
    for directory in (folder, folder / "detailed"):
        if directory.is_dir():
            yield from sorted(p for p in directory.glob("*.csv"))


def check_folder(folder) -> list[Finding]:
    """Every file in `folder` (and `folder/detailed`) whose name disagrees with its content. Read-only, and cheap: only
    each CSV's header and first row are read. Correctly named files are not returned."""
    findings = []
    for path in _csv_files(Path(folder)):
        try:
            parse_filename(path)
        except ValueError as e:
            findings.append(Finding(path, "unparseable", detail=str(e)))
            continue
        try:
            expected = expected_path(path)
        except (ValueError, OSError, KeyError) as e:
            findings.append(Finding(path, "unreadable", detail=str(e)))
            continue
        if expected != path:
            findings.append(Finding(path, "mismatch", expected))
    targets = {}
    for f in findings:
        if f.expected is not None:
            targets.setdefault(f.expected, []).append(f)
    out = []
    for f in findings:
        if f.expected is not None:
            pair = [(f.path, f.expected), (f.path.with_suffix(".npz"), f.expected.with_suffix(".npz"))]
            existing = [dst for src, dst in pair if (src.suffix == ".csv" or src.exists()) and dst.exists()]
            if existing:
                f = Finding(f.path, f.status, f.expected, f.detail, f"target exists: {existing[0].name}")
            elif len(targets[f.expected]) > 1:
                others = [o.path.name for o in targets[f.expected] if o is not f]
                f = Finding(f.path, f.status, f.expected, f.detail, f"same target as {others[0]}")
        out.append(f)
    return out


def apply_renames(findings) -> list[Finding]:
    """Rename each mismatch's CSV and `.npz` (if it has one) to the expected name. Returns the findings that were not
    renamed because they were refused, or because a target appeared meanwhile; those files are untouched."""
    skipped = []
    for f in findings:
        if f.status != "mismatch":
            continue
        if f.refused:
            skipped.append(f)
            continue
        pairs = [(f.path, f.expected)]
        if f.path.with_suffix(".npz").exists():
            pairs.append((f.path.with_suffix(".npz"), f.expected.with_suffix(".npz")))
        clash = next((dst for _, dst in pairs if dst.exists()), None)
        if clash is not None:
            skipped.append(Finding(f.path, f.status, f.expected, f.detail, f"target exists: {clash.name}"))
            continue
        # npz first, as `SimulationResult.save` writes it first: an existing CSV means a complete run
        for src, dst in reversed(pairs):
            src.rename(dst)
    return skipped


def main(argv=None) -> int:
    """CLI. Exit status 0 when the folder is clean (or everything found was renamed), else 1."""
    parser = argparse.ArgumentParser(prog="python -m anb.repair_names", description=__doc__.split("\n\n")[0])
    parser.add_argument("folder")
    parser.add_argument("--rename", action="store_true", help="rename the mismatched CSVs and their .npz files")
    args = parser.parse_args(argv)
    folder = Path(args.folder)
    if not folder.is_dir():
        parser.error(f"not a folder: {folder}")
    findings = check_folder(folder)
    mismatches = [f for f in findings if f.status == "mismatch"]
    others = [f for f in findings if f.status != "mismatch"]
    for f in others:
        print(f"{f.status}: {f.path}  ({f.detail})")
    for f in mismatches:
        note = f"  REFUSED ({f.refused})" if f.refused else ""
        print(f"mismatch: {f.path.name}\n      ->  {f.expected.name}{note}")
    refused = [f for f in mismatches if f.refused]
    print(f"\n{len(mismatches)} misnamed ({len(refused)} would be refused), {len(others)} unparseable or unreadable.")
    if not args.rename:
        print("Dry run: nothing changed. Add --rename to rename the misnamed files.")
        return 1 if findings else 0
    skipped = apply_renames(findings)
    for f in skipped:
        print(f"refused: {f.path.name} ({f.refused})")
    print(f"Renamed {len(mismatches) - len(skipped)} files (with their .npz), refused {len(skipped)}.")
    return 1 if skipped or others else 0


if __name__ == "__main__":
    sys.exit(main())
