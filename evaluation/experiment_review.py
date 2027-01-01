"""Review Role A's hyperparameter experiments: what did each one change, and did it help?

A fair ablation changes ONE setting at a time compared with the base run. If an experiment
changes several settings, we can't tell which one caused the result, so we flag it.
Run: python -m evaluation.experiment_review
"""
import csv
import re
from pathlib import Path

EXPERIMENTS = Path("AeroTwin/outputs/metrics/experiment_comparison.csv")


def parse_config(text):
    """'layers=[64, 64], lr=0.001, lbfgs=False' -> {'layers': '[64, 64]', 'lr': '0.001', ...}.
    Values stay strings so that '0.001' and '1e-3' style differences are still visible."""
    # A key is a word followed by '='; its value runs until the next ', word=' or the end.
    pairs = re.findall(r"(\w+)=(.*?)(?=, \w+=|$)", text)
    return {k: v.strip() for k, v in pairs}


def load_experiments(path=EXPERIMENTS):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["config"] = parse_config(r["configuration"])
        r["rmse_K"] = float(r["rmse_K"])
        r["training_time_sec"] = float(r["training_time_sec"])
    return rows


def changes(base, other):
    """Settings whose value differs from the base run, as {key: (base_value, new_value)}."""
    keys = sorted(set(base) | set(other))
    return {k: (base.get(k), other.get(k)) for k in keys if base.get(k) != other.get(k)}


def review(rows):
    """One dict per non-base experiment: what changed, RMSE and time change vs base, fair or not."""
    base = rows[0]
    out = []
    for r in rows[1:]:
        diff = changes(base["config"], r["config"])
        out.append({
            "id": r["experiment_id"],
            "changed": diff,
            "rmse_change": (r["rmse_K"] - base["rmse_K"]) / base["rmse_K"],
            "time_change": (r["training_time_sec"] - base["training_time_sec"]) / base["training_time_sec"],
            "fair": len(diff) == 1,
        })
    return out


def format_table(results):
    lines = ["| experiment | what changed vs base | RMSE change | time change | one change only? |",
             "|---|---|---|---|---|"]
    for r in results:
        what = "; ".join(f"{k}: {a} -> {b}" for k, (a, b) in r["changed"].items())
        lines.append(f"| {r['id']} | {what} | {100 * r['rmse_change']:+.0f}% | "
                     f"{100 * r['time_change']:+.0f}% | {'yes' if r['fair'] else 'NO'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    rows = load_experiments()
    print(f"Base: {rows[0]['experiment_id']}, RMSE {rows[0]['rmse_K']:.2f} K")
    results = review(rows)
    print(format_table(results))
    best = min(rows, key=lambda r: r["rmse_K"])
    print(f"\nBest: {best['experiment_id']} (RMSE {best['rmse_K']:.2f} K)")
    print(f"{sum(not r['fair'] for r in results)} of {len(results)} experiments change more than one setting")
