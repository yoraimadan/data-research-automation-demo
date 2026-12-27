"""Paired benchmark on synthetic, independent supplier cases. No external I/O."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

SEED = 731
KEY = ["supplier", "ref", "cents"]


def simulate(n: int = 600, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each case is a separate supplier. IDs establish truth before corruption."""
    if n < 1:
        raise ValueError("At least one supplier required")
    rng = np.random.default_rng(seed)
    statements, ledger = [], []
    for i in range(n):
        supplier, ref = f"S{i:04}", f"INV-{i:04}"
        cents = int(rng.integers(100, 100_000))
        known = rng.random() < 0.8
        printed = f" inv {i:04} " if rng.random() < 0.25 else ref
        statements.append((supplier, printed, cents, f"L{i}" if known else ""))
        if known:
            ledger.append((supplier, ref, cents, f"L{i}"))
        if rng.random() < 0.12:
            # A distinct invoice may collide after punctuation is stripped.
            ledger.append((supplier, ref.replace("-", ""), cents, f"D{i}"))
        ledger.append((supplier, ref, cents + 1, f"X{i}"))
    return (pd.DataFrame(statements, columns=KEY + ["truth"]),
            pd.DataFrame(ledger, columns=KEY + ["invoice"]))


def match(rows: pd.DataFrame, ledger: pd.DataFrame, normalize: bool) -> pd.Series:
    """Return an invoice ID for a unique candidate, blank for human review."""
    left, right = rows[KEY].copy(), ledger[KEY + ["invoice"]].copy()
    for frame in (left, right):
        if frame[KEY].isna().any().any():
            raise ValueError("Missing key")
        if normalize:
            frame["ref"] = frame.ref.str.upper().str.replace(r"[-\s]", "", regex=True)
        if frame.ref.str.strip().eq("").any():
            raise ValueError("Empty reference")
    unique = right.loc[~right.duplicated(KEY, keep=False)]
    found = left.merge(unique, on=KEY, how="left", validate="m:1", sort=False)
    return found.invoice.fillna("").set_axis(rows.index)


def paired(a: np.ndarray, b: np.ndarray, seed: int = SEED) -> dict:
    """Exact McNemar test and paired percentile bootstrap, one row per supplier."""
    if a.shape != b.shape or a.ndim != 1 or not a.size:
        raise ValueError("Nonempty aligned vectors required")
    diff = b.astype(int) - a.astype(int)
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    rng = np.random.default_rng(seed + 1)
    means = np.concatenate([rng.choice(diff, (100, len(diff))).mean(axis=1)
                            for _ in range(50)])
    low, high = np.quantile(means, [0.025, 0.975])
    return dict(wins=wins, losses=losses, p=p, delta=100 * diff.mean(),
                low=100 * low, high=100 * high)


def run(folder: Path) -> None:
    rows, ledger = simulate()
    rows["exact"] = match(rows, ledger, False)
    rows["normalized"] = match(rows, ledger, True)
    scores = []
    lines = ["# Benchmark results", "", f"{len(rows)} synthetic suppliers · seed {SEED}",
             "", "| Rule | Correct links | Wrong links | Sent to review |",
             "|---|---:|---:|---:|"]
    for name in ("exact", "normalized"):
        linked = rows[name].ne("")
        correct = linked & rows[name].eq(rows.truth)
        scores.append(correct.to_numpy())
        lines.append(f"| {name} | {correct.sum()} | {(linked & ~correct).sum()} | {(~linked).sum()} |")
    s = paired(*scores)
    lines += ["", "## Correct links per 100 statements", "",
              f"Change after normalization: {s['delta']:+.2f} percentage points "
              f"(95% paired bootstrap interval {s['low']:.2f} to {s['high']:.2f}).",
              f"New correct links: {s['wins']}. Lost correct links: {s['losses']}. "
              f"Two-sided exact McNemar p = {s['p']:.3g}.", "",
              "Normalization can also merge distinct references. Review rescued "
              "matches before posting. No financial actions are performed."]
    folder.mkdir(exist_ok=True, parents=True)
    rows.to_csv(folder / "cases.csv", index=False)
    ledger.to_csv(folder / "ledger.csv", index=False)
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(Path("output"))
