"""Plot saved training metrics, checkpoint history, or captured training output.

Examples:
    python3 plot_training.py path/to/training_metrics.csv
    python3 plot_training.py path/to/checkpoint.pt -o training.png
    python3 plot_training.py path/to/training.log
"""

import argparse
import csv
import math
import re
from pathlib import Path

import torch

if __package__:
    from .training_pipeline import plot_training_history
else:
    from training_pipeline import plot_training_history


_LOG_LINE = re.compile(
    r"^\s*episode:\s*(\S+)\s+steps:\s*(\S+)\s+reward:\s*(\S+)\s+visited:\s*(\S+)\s*$"
)
_REQUIRED = ("episode", "steps", "reward", "visited_fraction")
_OPTIONAL = ("policy_loss", "value_loss", "entropy")


def load_history(path):
    """Load recorded episode metrics; old checkpoints do not contain them."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames is None or not set(_REQUIRED).issubset(reader.fieldnames):
                raise ValueError(f"CSV must contain columns: {', '.join(_REQUIRED)}")
            records = list(reader)
    elif path.suffix.lower() == ".pt":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not checkpoint.get("training_history"):
            raise ValueError(
                "This checkpoint has no recorded training history. "
                "Use its training CSV or captured console log if available."
            )
        records = checkpoint["training_history"]
    else:
        records = []
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                if not re.match(r"^\s*episode:", line):
                    continue
                match = _LOG_LINE.match(line)
                if match is None:
                    raise ValueError(f"Malformed episode line {line_number} in {path}")
                records.append(dict(zip(_REQUIRED, match.groups())))

    if not records:
        raise ValueError(f"No recorded episode metrics found in {path}")
    history = []
    for index, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"Invalid record {index} in {path}")
        row = {}
        for key in _REQUIRED + _OPTIONAL:
            value = record.get(key)
            if value is None or value == "":
                if key in _REQUIRED:
                    raise ValueError(f"Missing {key} in record {index} of {path}")
                row[key] = None
                continue
            try:
                number = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid {key} in record {index} of {path}: {value!r}") from error
            if not math.isfinite(number):
                raise ValueError(f"Non-finite {key} in record {index} of {path}")
            if key in ("episode", "steps"):
                if not number.is_integer() or number < 1:
                    raise ValueError(f"{key} must be a positive integer in record {index} of {path}")
                row[key] = int(number)
            else:
                row[key] = number
        if history and row["episode"] <= history[-1]["episode"]:
            raise ValueError(f"Episode numbers must be strictly increasing in {path}")
        history.append(row)
    return history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="training metrics CSV, checkpoint .pt, or console log")
    parser.add_argument("-o", "--output", type=Path, help="output PNG (default: INPUT_plot.png)")
    args = parser.parse_args(argv)
    output = args.output or args.input.with_name(f"{args.input.stem}_plot.png")
    if output.exists():
        parser.error(f"Output already exists: {output}; choose another output path")
    if output.suffix.lower() != ".png":
        parser.error("Output must have a .png extension")
    try:
        history = load_history(args.input)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    plot_training_history(history, output)
    print(f"Plotted {len(history)} episodes to {output}")


if __name__ == "__main__":
    main()
