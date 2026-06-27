"""Read TensorBoard event files and export scalar summaries.

Usage:
    python read_summaries.py [logdir] [--out OUT_DIR] [--plot]

Defaults:
    logdir = checkpoints/smplx/summaries
    out    = checkpoints/smplx/summaries_export
"""

import argparse
import json
import os
from collections import defaultdict

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load_events(logdir: str) -> EventAccumulator:
    ea = EventAccumulator(
        logdir,
        size_guidance={
            "scalars": 0,
            "tensors": 0,
            "histograms": 1,
            "images": 1,
            "audio": 1,
        },
    )
    ea.Reload()
    return ea


def export_scalars(ea: EventAccumulator, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    scalar_tags = ea.Tags().get("scalars", [])

    summary = {}
    grouped_csv = defaultdict(list)

    for tag in scalar_tags:
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        wall_times = [e.wall_time for e in events]

        safe_name = tag.replace("/", "_").replace(" ", "_")
        csv_path = os.path.join(out_dir, f"{safe_name}.csv")
        with open(csv_path, "w") as f:
            f.write("step,wall_time,value\n")
            for s, w, v in zip(steps, wall_times, values):
                f.write(f"{s},{w},{v}\n")

        summary[tag] = {
            "num_points": len(values),
            "first_step": steps[0] if steps else None,
            "last_step": steps[-1] if steps else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "last_value": values[-1] if values else None,
            "csv": csv_path,
        }

        group = tag.split("/")[0] if "/" in tag else "misc"
        grouped_csv[group].append((tag, steps, values))

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def maybe_plot(summary: dict, ea: EventAccumulator, out_dir: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not installed, skipping plots. `pip install matplotlib`")
        return

    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    for tag in summary:
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        if not steps:
            continue

        plt.figure(figsize=(8, 4))
        plt.plot(steps, values, linewidth=1)
        plt.title(tag)
        plt.xlabel("step")
        plt.ylabel("value")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        safe_name = tag.replace("/", "_").replace(" ", "_")
        plt.savefig(os.path.join(plot_dir, f"{safe_name}.png"), dpi=120)
        plt.close()

    print(f"[plot] wrote PNGs to {plot_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "logdir",
        nargs="?",
        default="checkpoints/smplx/summaries",
        help="Directory containing events.out.tfevents.* files",
    )
    parser.add_argument(
        "--out",
        default="checkpoints/smplx/summaries_export",
        help="Output directory for CSV/JSON exports",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Also save PNG plots for each scalar tag",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.logdir):
        raise SystemExit(f"logdir not found: {args.logdir}")

    print(f"[load] reading events from {args.logdir} ...")
    ea = load_events(args.logdir)

    tags = ea.Tags()
    print(f"[load] found tags: scalars={len(tags.get('scalars', []))}, "
          f"tensors={len(tags.get('tensors', []))}, "
          f"images={len(tags.get('images', []))}, "
          f"histograms={len(tags.get('histograms', []))}")

    summary = export_scalars(ea, args.out)

    print(f"\n[export] wrote {len(summary)} scalar series to {args.out}")
    print(f"[export] summary.json contains per-tag stats\n")

    print(f"{'tag':<50} {'n':>6} {'last':>14} {'min':>14} {'max':>14}")
    print("-" * 100)
    for tag, info in sorted(summary.items()):
        print(
            f"{tag:<50} {info['num_points']:>6} "
            f"{info['last_value']:>14.6g} "
            f"{info['min']:>14.6g} "
            f"{info['max']:>14.6g}"
        )

    if args.plot:
        maybe_plot(summary, ea, args.out)


if __name__ == "__main__":
    main()
