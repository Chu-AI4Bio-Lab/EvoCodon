"""Score a CDS and extract protein/CDS embeddings."""

import argparse
import json

from evocodon import EvoCodon


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--protein", required=True)
    parser.add_argument("--cds", required=True)
    parser.add_argument("--species", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    api = EvoCodon(checkpoint=args.checkpoint, device=args.device)
    payload = {
        "scores": api.score_cds(args.protein, args.cds, args.species),
        "embedding": api.embedding(args.protein, args.cds, args.species),
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
