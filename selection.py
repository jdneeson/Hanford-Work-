# selection.py

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EventSelection:
    run: str
    event_names: frozenset[str]
    criteria: tuple[dict[str, Any], ...] = ()
    sources: tuple[str, ...] = ()

    @classmethod
    def from_correlation(
        cls,
        run: str,
        correlation_file: str | Path,
    ) -> "EventSelection":
        path = Path(correlation_file)

        with path.open(encoding="utf-8") as file:
            data = json.load(file)

        names = data.get("glitch_names")
        if not isinstance(names, list) or not all(
            isinstance(name, str) for name in names
        ):
            raise ValueError(
                f"{path} must contain a list of string event names "
                "under 'glitch_names'"
            )

        return cls(
            run=run,
            event_names=frozenset(names),
            criteria=({"type": "correlation_results"},),
            sources=(str(path),),
        )

    def intersect(
        self,
        names: Iterable[str],
        *,
        criterion: dict[str, Any],
        source: str | Path | None = None,
    ) -> "EventSelection":
        """Return a selection containing only names also in the supplied set."""
        sources = self.sources
        if source is not None:
            sources += (str(source),)

        return EventSelection(
            run=self.run,
            event_names=self.event_names & set(names),
            criteria=self.criteria + (criterion,),
            sources=sources,
        )

    def save(self, filename: str | Path) -> None:
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "run": self.run,
            "event_count": len(self.event_names),
            "event_names": sorted(self.event_names),
            "criteria": list(self.criteria),
            "sources": list(self.sources),
        }

        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        filename: str | Path,
        *,
        expected_run: str | None = None,
    ) -> "EventSelection":
        path = Path(filename)

        with path.open(encoding="utf-8") as file:
            data = json.load(file)

        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported selection manifest version in {path}")

        run = data.get("run")
        if not isinstance(run, str):
            raise ValueError(f"Selection manifest {path} has no valid run name")
        if expected_run is not None and run != expected_run:
            raise ValueError(
                f"Selection is for {run}, but this analysis is using "
                f"{expected_run}"
            )

        names = data.get("event_names")
        if not isinstance(names, list) or not all(
            isinstance(name, str) for name in names
        ):
            raise ValueError(
                f"Selection manifest {path} must contain string event_names"
            )

        return cls(
            run=run,
            event_names=frozenset(names),
            criteria=tuple(data.get("criteria", [])),
            sources=tuple(data.get("sources", [])),
        )