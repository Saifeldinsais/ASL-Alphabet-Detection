"""Build a train/val/test split manifest (splits.csv) from two ASL alphabet datasets.

Purpose:
    train + val come ONLY from Kaggle `grassknoted/asl-alphabet`; the test set is the
    separate external dataset `danrasband/asl-alphabet-test`. Output: one CSV with
    columns filepath (absolute), dataset, label, frame, split.

Why a block split (train/val)?
    grassknoted images are frames from short video bursts, so consecutive frame
    numbers (A1.jpg, A2.jpg, ...) are near-identical. A random split puts
    near-duplicates in both train and val and inflates accuracy. The default
    "block" strategy sorts each class by frame number: first (1 - val_ratio) is
    train, the rest is val, with `--gap` frames dropped at the start of val.

Why an external test set?
    It has different people and backgrounds, so the score honestly measures
    generalisation to new signers. Never tune on it (hyperparameters, thresholds,
    early stopping): use val for that and touch test once at the end.

Balance check:
    `check_balance` verifies the grassknoted split is stratified and balanced (same train
    count and same val count in every class, val fraction == val_ratio per class) and
    reports offending classes; `--equalize` trims every class to the per-split minimum
    (train keeps the first k frames, val the last k in block mode) so counts are equal.

Kaggle usage:
    Attach BOTH datasets via "Add Input", then either
        !python make_split.py
    or paste this file into a cell and call `make_split()`; then
        import pandas as pd; splits = pd.read_csv("/kaggle/working/splits.csv")
    (run from /kaggle/working or pass --out /kaggle/working/splits.csv).
    The tiny grassknoted `asl_alphabet_test` folder is always ignored.
"""
from __future__ import annotations

import argparse
import os
import random
import re
from pathlib import Path

import pandas as pd

IMG_EXTS = {".jpg", ".jpeg", ".png"}
FRAME_RE = re.compile(r"(\d+)$")
CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + ["del", "nothing", "space"]
CANON = {c.lower(): c for c in CLASSES}  # case-insensitive folder name -> canonical label


def _is_class_root(names) -> bool:
    return {"a", "b", "c"} <= {n.lower() for n in names}


def find_class_roots(bases) -> list[Path]:
    """All dirs under `bases` that directly contain class folders (A, B, C, ... any case)."""
    roots = []
    for base in bases:
        if not Path(base).is_dir():
            continue
        for dirpath, dirnames, _ in os.walk(base):
            if _is_class_root(dirnames):
                roots.append(Path(dirpath).resolve())
                dirnames[:] = []  # do not descend into class folders
            else:  # grassknoted's tiny test folder
                dirnames[:] = [d for d in dirnames if d.lower() != "asl_alphabet_test"]
    return roots


def _bases(search_root) -> list[Path]:
    if search_root is not None:
        return [Path(search_root)]
    local = (Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()) / "data" / "raw"
    return [Path("/kaggle/input"), local]


def _count_images(root: Path) -> int:
    return sum(Path(f).suffix.lower() in IMG_EXTS for _, _, fs in os.walk(root) for f in fs)


def _top_dir(path: Path, bases) -> Path:
    """The dataset folder (first level under a search base) containing `path`."""
    for b in bases:
        b = Path(b).resolve()
        if path != b and b in path.parents:
            return b / path.relative_to(b).parts[0]
    return path


def find_train_root(bases) -> Path:
    roots = [r for r in find_class_roots(bases) if "asl_alphabet_train" in r.as_posix()]
    if not roots:
        raise FileNotFoundError(f"No grassknoted class root (path containing 'asl_alphabet_train') under "
                                f"{[str(b) for b in bases]}. Attach grassknoted/asl-alphabet or pass --train-root.")
    return roots[0]


def find_test_root(bases, train_root: Path) -> Path:
    train_top = _top_dir(train_root, bases)
    cands = [r for r in find_class_roots(bases)
             if r != train_root and train_top not in (r, *r.parents) and train_root not in r.parents]
    if not cands:
        raise FileNotFoundError(
            'No external test dataset found. Attach danrasband/asl-alphabet-test via "Add Input" '
            "or pass --test-root.")
    if len(cands) == 1:
        return cands[0]
    counts = {c: _count_images(c) for c in cands}
    best = max(cands, key=counts.get)
    print(f"WARNING: several candidate test roots, using the one with most images ({best}):")
    for c in cands:
        print(f"  {c} ({counts[c]} images)")
    return best


def _frame(p: Path) -> int | None:
    m = FRAME_RE.search(p.stem)
    return int(m.group(1)) if m else None


def _collect(root: Path) -> dict[str, list[Path]]:
    """{canonical label: image files}; unmapped folders are skipped with a warning."""
    out: dict[str, list[Path]] = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        label = CANON.get(d.name.lower())
        if label is None:
            print(f"WARNING: skipping folder '{d.name}' in {root} (not a known class)")
            continue
        files = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS]
        out.setdefault(label, []).extend(files)
    for files in out.values():  # numbered files by frame; unnumbered last, by name
        files.sort(key=lambda f: (_frame(f) is None, _frame(f) or 0, f.name))
    return out


def _row(f: Path, dataset: str, label: str, split: str):
    return (f.resolve().as_posix(), dataset, label, _frame(f), split)


def make_split(train_root=None, test_root=None, val_ratio: float = 0.15, strategy: str = "block",
               gap: int = 10, seed: int = 42, search_root=None,
               equalize: bool = False) -> pd.DataFrame:
    """Return DataFrame [filepath, dataset, label, frame, split]; gap-dropped frames are omitted.

    Roots default to auto-discovery. `search_root` only overrides where discovery looks (tests).
    """
    if not 0 < val_ratio < 1:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    if strategy not in ("block", "random"):
        raise ValueError("strategy must be 'block' or 'random'")
    bases = _bases(search_root)
    train_root = Path(train_root).resolve() if train_root else find_train_root(bases)
    test_root = Path(test_root).resolve() if test_root else find_test_root(bases, train_root)
    print(f"Train root (grassknoted): {train_root}")
    print(f"Test root  (external):    {test_root}")

    rng = random.Random(seed)
    rows, dropped = [], 0
    train_files = _collect(train_root)
    tr_rows: dict[str, list] = {}
    va_rows: dict[str, list] = {}
    for label, files in sorted(train_files.items()):
        n_train = round(len(files) * (1 - val_ratio))
        if strategy == "random":
            rng.shuffle(files)
            skip = 0
        else:
            skip = min(gap, len(files) - n_train)
        dropped += skip
        tr_rows[label] = [_row(f, "grassknoted", label, "train") for f in files[:n_train]]
        va_rows[label] = [_row(f, "grassknoted", label, "val") for f in files[n_train + skip:]]
    trimmed = 0
    if equalize and tr_rows:
        kt = min(map(len, tr_rows.values()))
        kv = min(map(len, va_rows.values()))
        for label in tr_rows:
            trimmed += len(tr_rows[label]) - kt + len(va_rows[label]) - kv
            tr_rows[label] = tr_rows[label][:kt]
            # block: keep the LAST kv frames so the train/val gap only grows
            va_rows[label] = va_rows[label][len(va_rows[label]) - kv:] if strategy == "block" else va_rows[label][:kv]
    for label in tr_rows:
        rows += tr_rows[label] + va_rows[label]
    test_files = _collect(test_root)
    for label, files in sorted(test_files.items()):
        rows += [_row(f, "external", label, "test") for f in files]

    for a, b, name in ((train_files, test_files, "test"), (test_files, train_files, "train")):
        missing = [c for c in CLASSES if c in a and c not in b]
        if missing:
            print(f"WARNING: classes in {'train' if name == 'test' else 'test'} but missing from {name}: {missing}")
    df = pd.DataFrame(rows, columns=["filepath", "dataset", "label", "frame", "split"])
    df["frame"] = df["frame"].astype("Int64")
    df.attrs["dropped"] = dropped
    df.attrs["trimmed"] = trimmed
    df.attrs["equalized"] = equalize
    df.attrs["source_counts"] = {k: len(v) for k, v in train_files.items()}
    return df


def print_summary(df: pd.DataFrame) -> None:
    dropped = df.attrs.get("dropped", 0)
    trimmed = df.attrs.get("trimmed", 0)
    print(f"Images kept: {len(df)} | dropped by gap: {dropped} | trimmed by --equalize: {trimmed} "
          f"| found: {len(df) + dropped + trimmed}")
    per_class = df.groupby(["split", "label"]).size().groupby("split")
    counts = df["split"].value_counts()
    table = pd.DataFrame({
        "count": counts,
        "pct": (counts / len(df) * 100).round(2),
        "min/class": per_class.min(),
        "max/class": per_class.max(),
    }).reindex(["train", "val", "test"])
    print(table.to_string())


def _off_mode(counts: pd.Series) -> dict:
    mode = counts.mode().min()
    return {"mode": int(mode), "off": {k: int(v) for k, v in counts.items() if v != mode}}


def check_balance(df: pd.DataFrame, val_ratio: float = 0.15) -> bool:
    """Print a PASS/FAIL report that the grassknoted split is balanced and stratified."""
    g = df[df["dataset"] == "grassknoted"]
    src = pd.Series(df.attrs.get("source_counts", {}), dtype="int64")
    if src.empty:  # fall back to kept counts if attrs are missing
        src = g.groupby("label").size()
    table = pd.DataFrame({"train": g[g["split"] == "train"].groupby("label").size(),
                          "val": g[g["split"] == "val"].groupby("label").size()}).reindex(src.index).fillna(0).astype(int)
    table["source"] = src
    table["total"] = table["train"] + table["val"]
    table["train_frac"] = (table["train"] / table["source"]).round(4)
    table["val_frac"] = (table["val"] / table["source"]).round(4)
    print("\n--- Balance check (grassknoted) ---")
    print(f"Classes found: {len(table)} | val_ratio={val_ratio}")
    checks = {}
    missing = [c for c in table.index if table.loc[c, "train"] == 0 or table.loc[c, "val"] == 0]
    absent = [c for c in CLASSES if c not in table.index]
    checks["(a) every class present in train and val"] = not missing and not absent
    eq = bool(df.attrs.get("equalized"))
    keys = (("(b) equal train count per class", "train"), ("(c) equal val count per class", "val"))
    for key, col in keys + (() if eq else (("(e) equal source count per class", "source"),)):
        checks[key] = table[col].nunique() == 1
    # after --equalize every class is judged against the smallest source (the effective size)
    ref = pd.Series(table["source"].min(), index=table.index) if eq else table["source"]
    tol = 1 / ref.clip(lower=1) + 1e-9
    bad_frac = table.index[((table["train"] / ref - (1 - val_ratio)).abs() > tol)]
    checks["(d) per-class train fraction == 1 - val_ratio (+-1 image)"] = len(bad_frac) == 0
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if eq:
        print(f"INFO  (e) source counts min={table['source'].min()} max={table['source'].max()} "
              f"(equalized: trimmed {df.attrs.get('trimmed', 0)} rows; (d) judged vs smallest source)")
    for col in ("source", "train", "val"):
        print(f"  {col:6s} per class: min={table[col].min()} max={table[col].max()}")
    if missing or absent:
        print(f"  classes missing from a split: {sorted(set(missing) | set(absent))}")
    for col in ("source", "train", "val"):
        info = _off_mode(table[col])
        if info["off"]:
            print(f"  {col} count differs from mode ({info['mode']}): {info['off']}")
    if len(bad_frac):
        print("  classes with off-ratio train fraction (source, train, val): "
              f"{ {c: tuple(table.loc[c, ['source', 'train', 'val']]) for c in bad_frac} }")
    ext = df[df["dataset"] == "external"].groupby("label").size()
    if len(ext):
        info = _off_mode(ext)
        print(f"  external test (info): per class min={ext.min()} max={ext.max()} mode={info['mode']}"
              + (f" | differ from mode: {info['off']}" if info["off"] else ""))
    return all(checks.values())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train-root", help="grassknoted class root (auto-discovered if omitted)")
    ap.add_argument("--test-root", help="external test class root (auto-discovered if omitted)")
    ap.add_argument("--out", default="splits.csv", help="output CSV (default: ./splits.csv)")
    ap.add_argument("--val-ratio", type=float, default=0.15, help="fraction of train-dataset frames for val")
    ap.add_argument("--strategy", choices=["block", "random"], default="block")
    ap.add_argument("--gap", type=int, default=10, help="frames dropped at the start of val (block only)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--search-root", default=None, help=argparse.SUPPRESS)  # testing: replaces /kaggle/input
    ap.add_argument("--equalize", action="store_true",
                    help="trim every grassknoted class to the per-split minimum count")
    args = ap.parse_args()
    df = make_split(args.train_root, args.test_root, args.val_ratio, args.strategy, args.gap, args.seed,
                    args.search_root, args.equalize)
    df.to_csv(args.out, index=False)
    print_summary(df)
    ok = check_balance(df, args.val_ratio)
    print("BALANCE CHECK: PASSED" if ok else
          "BALANCE CHECK: FAILED \u2014 rerun with --equalize to trim classes to equal counts")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
