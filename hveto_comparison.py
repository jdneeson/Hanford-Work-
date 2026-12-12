import argparse 
import json
import math
from pathlib import Path

from tools import iter_events
from run_config import RunConfig 
from selection import EventSelection


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare correlated events with Hveto triggers."
    )
    parser.add_argument(
        "--run",
        default="O4c_LHO",
        help="Run identifier, for example O4c_LHO",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        help="Selection manifest; omit to use all correlated events",
    )
    return parser.parse_args()


args = parse_args()
run = RunConfig.from_name(args.run)

DATA_PATH = run.data_path
CORRELATION_FILE = run.correlation_file

HVETO_FILES = [
    Path("hveto_REFL_A_LF_OUT.txt"),
    Path("hveto_DHARD_Y_OUT.txt"),
]

def load_hveto_names(filename):
    names = set()

    with filename.open(encoding="utf-8") as file:
        next(file, None)  # Skip the header.

        for line_number, line in enumerate(file, start=2):
            fields = line.split()
            if not fields:
                continue

            try:
                event_time = float(fields[0])
            except ValueError:
                print(
                    f"Skipping invalid time in {filename}, "
                    f"line {line_number}: {line.rstrip()}"
                )
                continue

            rounded_time = math.floor(event_time)
            names.add(f"event_{rounded_time}.000000")

    return names


if args.selection is None:
    with CORRELATION_FILE.open(encoding="utf-8") as file:
        correlation_data = json.load(file)

    search_names = set(correlation_data["glitch_names"])
else:
    selection = EventSelection.load(
        args.selection,
        expected_run=run.name,
    )
    search_names = set(selection.event_names)

# iter_events accepts a directory and reads events from its *.h5 shards.
shard_names = {
    event["name"]
    for event in iter_events(DATA_PATH)
}

# Compare only triggers for which event data is available in the shards.
search_names_in_shards = search_names & shard_names
hveto_names = [load_hveto_names(path) for path in HVETO_FILES]
hveto_names_in_shards = [names & shard_names for names in hveto_names]

print(f"Events found in shards: {len(shard_names)}")
print(
    f"Search triggers found in shards: "
    f"{len(search_names_in_shards)} of {len(search_names)}"
)

overlaps = [
    search_names_in_shards & names
    for names in hveto_names_in_shards
]

for filename, hveto_set, overlap in zip(
    HVETO_FILES,
    hveto_names_in_shards,
    overlaps,
):
    print(f"\n{filename}:")
    if search_names_in_shards:
        print(
            f"  Search triggers also in Hveto: "
            f"{len(overlap) / len(search_names_in_shards):.1%}"
        )
    else:
        print("  No search triggers found in the shard data.")

    if hveto_set:
        print(
            f"  Hveto triggers also in search: "
            f"{len(overlap) / len(hveto_set):.1%}"
        )
    else:
        print("  No Hveto triggers found in the shard data.")

if len(overlaps) >= 2:
    print(
        "\nTriggers shared by both Hveto lists and the search: "
        f"{len(overlaps[0] & overlaps[1])}"
    )
    print(
        "Triggers shared by both Hveto lists: "
        f"{len(hveto_names_in_shards[0] & hveto_names_in_shards[1])}"
    )