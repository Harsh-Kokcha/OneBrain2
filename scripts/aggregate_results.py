"""Turn results/<sweep>/<variant>/seed<k>/eval_<emb>.json into a markdown table.

  python scripts/aggregate_results.py results/cross_embodiment
  python scripts/aggregate_results.py results/wm_selection --paired-baseline policy_only

Columns: mean success across seeds with a 95% t-interval (training variance), the per-seed
values, and a bootstrap interval over all pooled episodes (evaluation noise). With
--paired-baseline, each variant is also compared to the baseline on identical episode seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from onebrain.eval.stats import bootstrap_ci, paired_bootstrap_diff, t_ci


def load(root: Path):
    data = defaultdict(lambda: defaultdict(dict))   # emb -> variant -> seed -> result
    for f in sorted(root.glob("*/seed*/eval_*.json")):
        variant, seed = f.parts[-3], int(f.parts[-2][4:])
        r = json.loads(f.read_text())
        data[r["embodiment"]][variant][seed] = r
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--paired-baseline", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    data = load(root)
    if not data:
        sys.exit(f"no eval_*.json files under {root}")

    lines = [f"# Results: {root.name}", ""]
    for emb, variants in data.items():
        lines += [f"## {emb}", "", "| variant | success (mean ± 95% CI over seeds) | per-seed | pooled-episode bootstrap 95% | n_seeds × episodes |",
                  "|---|---|---|---|---|"]
        for variant, seeds in sorted(variants.items()):
            rates = [seeds[s]["success_rate"] for s in sorted(seeds)]
            pooled = [e["success"] for s in sorted(seeds) for e in seeds[s]["episodes"]]
            m, hw = t_ci(rates)
            bm, lo, hi = bootstrap_ci(pooled)
            hw_s = f"± {hw * 100:.1f}" if hw == hw else "(1 seed)"
            n_ep = seeds[sorted(seeds)[0]]["n_episodes"]
            lines.append(f"| {variant} | **{m * 100:.1f}%** {hw_s} | {', '.join(f'{r * 100:.0f}' for r in rates)} | "
                         f"[{lo * 100:.1f}, {hi * 100:.1f}] | {len(rates)} × {n_ep} |")
        if args.paired_baseline and args.paired_baseline in variants:
            base = variants[args.paired_baseline]
            lines += ["", f"Paired difference vs `{args.paired_baseline}` (same episode seeds):", "",
                      "| variant | Δ success | 95% CI |", "|---|---|---|"]
            for variant, seeds in sorted(variants.items()):
                if variant == args.paired_baseline:
                    continue
                common = sorted(set(seeds) & set(base))
                a = [e["success"] for s in common for e in base[s]["episodes"]]
                b = [e["success"] for s in common for e in seeds[s]["episodes"]]
                if len(a) != len(b) or not a:
                    continue
                d, lo, hi = paired_bootstrap_diff(a, b)
                lines.append(f"| {variant} | {d * 100:+.1f} pts | [{lo * 100:+.1f}, {hi * 100:+.1f}] |")
        lines.append("")
    text = "\n".join(lines)
    out = Path(args.out) if args.out else root / "summary.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
