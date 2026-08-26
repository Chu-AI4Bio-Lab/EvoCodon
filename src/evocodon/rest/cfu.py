"""Codon-frequency-usage (CFU) database access for ReST."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from evocodon.data.species import DEFAULT_SPECIES_TABLE, SpeciesLibrary, SpeciesRecord


@dataclass(frozen=True)
class CFUQuery:
    requested_name: str
    matched_name: str
    frequencies: dict[str, float]
    conditioning_vector: list[float]


class CFURepository:
    """Resolve source and target species against one versioned CFU table."""

    def __init__(self, table_path: str | Path = DEFAULT_SPECIES_TABLE):
        self.table_path = Path(table_path).expanduser().resolve()
        self.library = SpeciesLibrary(self.table_path)

    def query(self, species: str) -> CFUQuery:
        record: SpeciesRecord = self.library.resolve(species)
        return CFUQuery(
            requested_name=str(species),
            matched_name=record.name,
            frequencies=dict(record.frequencies),
            conditioning_vector=list(record.vector),
        )

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        with self.table_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
