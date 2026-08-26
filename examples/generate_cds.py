"""Minimal checkpoint-based synonymous CDS generation example."""

import argparse
import json

from evocodon import EvoCodon


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--protein", required=True)
    parser.add_argument("--species", required=True)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    api = EvoCodon(checkpoint=args.checkpoint, device=args.device)
    cds = api.generate(args.protein, args.species, temperature=args.temperature)
    scores = api.score_cds(args.protein, cds, args.species)
    print(json.dumps({"cds": cds, "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
