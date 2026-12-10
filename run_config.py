from dataclasses import dataclass
from pathlib import Path

RUNS = {
    'O4c_LHO': {
        'ifo' : 'H1',
        'start_gps' : 1422118818,
        'end_gps' : 1447459218,
    },
    'O4c_LLO' : {
        'ifo' : 'L1',
        'start_gps' : 1422118818,
        'end_gps' : 1447459218,
    },
    'O4b_LHO': {
        'ifo' : 'H1',
        'start_gps' : 1396742418,
        'end_gps' : 1422057618,
    },
    'O4b_LLO' : {
        'ifo' : 'L1',
        'start_gps' : 1396742418,
        'end_gps' : 1422057618,
    },
}

@dataclass(frozen=True)
class RunConfig:
    name: str
    ifo: str
    start_gps: float | None
    end_gps: float | None
    data_path: Path
    output_dir: Path
    lockloss_file: Path

    @property
    def omicron_file(self) -> Path:
        return self.output_dir / "omicron_triggers.csv"

    @property
    def correlation_file(self) -> Path:
        return self.output_dir / "correlation_results.json"

    def gps_interval(self) -> tuple[float, float]:
        """Return the configured run interval or explain what must be set."""
        if self.start_gps is None or self.end_gps is None:
            raise ValueError(
                f"GPS bounds are not configured for {self.name}; "
                "set start_gps and end_gps in RUNS"
            )
        if self.start_gps >= self.end_gps:
            raise ValueError(
                f"Invalid GPS interval for {self.name}: "
                f"{self.start_gps} >= {self.end_gps}"
            )
        return self.start_gps, self.end_gps

    @classmethod
    def from_name(
        cls,
        name: str,
        *,
        root: Path = Path("."),
    ) -> "RunConfig":
        if name not in RUNS:
            raise ValueError(
                f"Unknown run {name!r}. Configured runs: "
                f"{', '.join(sorted(RUNS))}"
            )

        settings = RUNS[name]
        root = Path(root)

        return cls(
            name=name,
            ifo=settings["ifo"],
            start_gps=settings["start_gps"],
            end_gps=settings["end_gps"],
            data_path=root / "data" / name,
            output_dir=root / "results" / name,
            lockloss_file=root / f"locklosses_{name}.json",
        )