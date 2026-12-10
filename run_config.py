from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunConfig:
    name: str
    data_path: Path
    correlation_file: Path
    lockloss_file: Path
    output_dir: Path

    @classmethod
    def from_name(cls, name: str, *, root: Path = Path(".")):
        if not name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid run identifier: {name!r}")

        return cls(
            name=name,
            data_path=root / "data" / name,
            correlation_file=root / f"correlation_results_{name}.json",
            lockloss_file=root / f"locklosses_{name}.json",
            output_dir=root / "results" / name,
        )