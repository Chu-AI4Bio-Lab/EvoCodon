"""Path-configurable replacement for the historical dataset counter."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--species-column", default="Species")
    parser.add_argument("--cds-column", default="CDS")
    args = parser.parse_args()
    species = Counter()
    rows = nucleotides = 0
    inputs = []
    for value in args.input:
        path = Path(value).expanduser().resolve()
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows += 1
                species[str(row.get(args.species_column, "")).strip()] += 1
                nucleotides += len(str(row.get(args.cds_column, "")).strip())
        inputs.append(str(path))
    result = {
        "inputs": inputs,
        "records": rows,
        "cds_nucleotides": nucleotides,
        "species_count": len([name for name in species if name]),
        "records_by_species": dict(species.most_common()),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
