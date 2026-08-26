"""Run ReST codon harmonization with explicit local checkpoints."""

import argparse
import json

from evocodon import ReSTHarmonizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--naturalness-checkpoint", required=True)
    parser.add_argument("--source-cds", required=True)
    parser.add_argument("--source-species", required=True)
    parser.add_argument("--target-species", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    harmonizer = ReSTHarmonizer(
        checkpoint=args.base_checkpoint,
        naturalness_checkpoint=args.naturalness_checkpoint,
        device=args.device,
    )
    result = harmonizer.harmonize(
        args.source_cds,
        args.source_species,
        args.target_species,
    )
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
