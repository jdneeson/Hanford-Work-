import argparse
import json

from run_config import RunConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge per-shard correlation results for a run."
    )
    parser.add_argument(
        "--run",
        required=True,
        help="Run identifier, for example O4c_LHO",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the merged correlation file if it already exists",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run = RunConfig.from_name(args.run)

    result_dir = run.output_dir / "correlation_parts"
    output = run.correlation_file

    if not result_dir.is_dir():
        raise FileNotFoundError(
            f"Correlation parts directory does not exist: {result_dir}"
        )

    part_files = sorted(result_dir.glob("correlation_*.json"))
    if not part_files:
        raise FileNotFoundError(
            f"No correlation shard files found in {result_dir}"
        )

    if output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Merged file already exists: {output}. "
            "Pass --overwrite to replace it."
        )

    glitch_names = set()
    templates = set()
    matches_by_event = {}

    for path in part_files:
        with path.open(encoding="utf-8") as file:
            result = json.load(file)

        templates.update(result["templates"])
        glitch_names.update(result["glitch_names"])

        for match in result.get("matches", []):
            event_name = match["event_name"]
            current = matches_by_event.get(event_name)

            if current is None or match["correlation"] > current["correlation"]:
                matches_by_event[event_name] = match

    merged = {
        "templates": sorted(templates),
        "glitch_names": sorted(glitch_names),
        "matches": [
            matches_by_event[event_name]
            for event_name in sorted(matches_by_event)
        ],
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(merged, indent=2),
        encoding="utf-8",
    )
    print(f"Merged {len(part_files)} files into {output}")


if __name__ == "__main__":
    main()