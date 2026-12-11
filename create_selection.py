import argparse
from pathlib import Path

from run_config import RunConfig
from selection import EventSelection
from tools import (
    iter_event_metadata,
    select_event_names,
    select_lockloss_event_names,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create an event-selection manifest for an observing run."
    )
    parser.add_argument("--run", required=True)

    parser.add_argument("--start-gps", type=float)
    parser.add_argument("--end-gps", type=float)

    parser.add_argument("--metric")
    parser.add_argument("--min-value", type=float)
    parser.add_argument("--max-value", type=float)

    lockloss = parser.add_mutually_exclusive_group()
    lockloss.add_argument(
        "--lockloss-associated",
        action="store_true",
        help="Select events marked associated in the lockloss table",
    )
    lockloss.add_argument(
        "--lockloss-within",
        type=float,
        help="Select events with a subsequent lockloss within this many seconds",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Where to save the selection manifest",
    )
    return parser


def main():
    parser = parse_args()
    args = parser.parse_args()

    if args.start_gps is not None and args.end_gps is not None:
        if args.start_gps > args.end_gps:
            parser.error("--start-gps must be <= --end-gps")

    has_metric_bound = (
        args.min_value is not None or args.max_value is not None
    )
    if has_metric_bound and not args.metric:
        parser.error("--metric is required with --min-value/--max-value")
    if args.metric and not has_metric_bound:
        parser.error("--metric requires --min-value or --max-value")

    run = RunConfig.from_name(args.run)
    selection = EventSelection.from_correlation(
        run.name,
        run.correlation_file,
    )

    if args.metric:
        metrics_file = run.output_dir / "timefreq_metrics.h5"
        names = select_event_names(
            metrics_file,
            metric=args.metric,
            minimum=args.min_value,
            maximum=args.max_value,
        )
        selection = selection.intersect(
            names,
            criterion={
                "type": "metric_threshold",
                "metric": args.metric,
                "minimum": args.min_value,
                "maximum": args.max_value,
            },
            source=metrics_file,
        )

    if args.lockloss_associated or args.lockloss_within is not None:
        association_file = run.output_dir / "lockloss_associations.json"
        names = select_lockloss_event_names(
            association_file,
            within_seconds=args.lockloss_within,
        )
        selection = selection.intersect(
            names,
            criterion={
                "type": "lockloss_association",
                "within_seconds": args.lockloss_within,
            },
            source=association_file,
        )

    # Keep only correlation events actually present in this run's shards,
    # applying the requested inclusive GPS bounds when supplied.
    shard_events = iter_event_metadata(
        run.data_path,
        event_names=selection.event_names,
        start_gps=args.start_gps,
        end_gps=args.end_gps,
    )
    available_names = {event["name"] for event in shard_events}
    selection = selection.intersect(
        available_names,
        criterion={
            "type": "gps_range",
            "start_gps": args.start_gps,
            "end_gps": args.end_gps,
        },
        source=run.data_path,
    )

    if not selection.event_names:
        raise ValueError("The selection contains no events")

    selection.save(args.output)
    print(f"Selected {len(selection.event_names)} events for {run.name}")
    print(f"Saved selection manifest: {args.output}")


if __name__ == "__main__":
    main()