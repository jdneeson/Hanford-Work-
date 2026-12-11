import json
from pathlib import Path

# Clean up directories first with: find . -maxdepth 1 -type f   -regextype posix-extended   -regex './correlation_results_[0-9]+\.json'   -exec mv -t corr_results -- {} +

RESULT_DIR = Path('corr_results')
OUTPUT = Path('correlation_results_O4b.json')

glitch_names = set()
templates = set()
matches_by_event = {}

for path in sorted(RESULT_DIR.glob('correlation_windowed_results_*.json')):
    with path.open() as file:
        result = json.load(file)

    templates.update(result['templates'])
    glitch_names.update(result['glitch_names'])

    for match in result.get('matches', []):
        event_name = match['event_name']
        current = matches_by_event.get(event_name)

        if current is None or match['correlation'] > current['correlation']:
            matches_by_event[event_name] = match

merged = {
    'templates': sorted(templates),
    'glitch_names': sorted(glitch_names),
    'matches': [
        matches_by_event[event_name]
        for event_name in sorted(matches_by_event)
    ],
}

OUTPUT.write_text(json.dumps(merged, indent=2))
print(f'Wrote {OUTPUT}')