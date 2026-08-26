import csv
import json
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path


RESOURCE_ROOT = Path(__file__).resolve().parents[1] / "resources"
DEFAULT_SPECIES_TABLE = RESOURCE_ROOT / "Species_Codon_Frequencies.csv"


@dataclass
class SpeciesRecord:
    name: str
    vector: list
    frequencies: dict


class SpeciesLibrary:
    def __init__(self, table_path=DEFAULT_SPECIES_TABLE):
        self.table_path = Path(table_path)
        self.codon_columns = []
        self.records = []
        self._by_exact = {}
        self._load()

    def _load(self):
        if not self.table_path.exists():
            raise FileNotFoundError(f"Species table not found: {self.table_path}")

        with self.table_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or reader.fieldnames[0] != "Species":
                raise ValueError("Species table must start with a 'Species' column.")
            self.codon_columns = [name for name in reader.fieldnames if name != "Species"]
            if len(self.codon_columns) != 64:
                raise ValueError(f"Species table must contain 64 codon columns, got {len(self.codon_columns)}.")

            for row in reader:
                name = row["Species"]
                frequencies = {codon: float(row[codon]) for codon in self.codon_columns}
                vector = _normalize_vector([frequencies[codon] for codon in self.codon_columns])
                record = SpeciesRecord(
                    name=name,
                    vector=vector,
                    frequencies=frequencies,
                )
                self.records.append(record)
                self._by_exact[name.lower()] = record

    def list_species(self, query=None, limit=100):
        query_norm = (query or "").strip().lower()
        matches = []
        for record in self.records:
            if not query_norm or query_norm in record.name.lower():
                matches.append(record.name)
            if len(matches) >= limit:
                break
        return matches

    def from_vector(self, vector, name="custom_vector"):
        values = [float(x) for x in vector]
        if len(values) != 64:
            raise ValueError(f"Species vector must contain 64 values, got {len(values)}.")
        return SpeciesRecord(
            name=name,
            vector=_normalize_vector(values),
            frequencies={codon: values[idx] for idx, codon in enumerate(self.codon_columns)},
        )

    def resolve(self, species_or_vector):
        if isinstance(species_or_vector, SpeciesRecord):
            return species_or_vector
        if isinstance(species_or_vector, (list, tuple)):
            return self.from_vector(species_or_vector)

        raw = str(species_or_vector or "").strip()
        if not raw:
            raise ValueError("Species name or 64-dimensional species vector is required.")

        if raw.startswith("["):
            try:
                return self.from_vector(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Species vector is not valid JSON: {exc}") from exc

        exact = self._by_exact.get(raw.lower())
        if exact:
            return exact

        contains = [record for record in self.records if raw.lower() in record.name.lower()]
        if len(contains) == 1:
            return contains[0]

        names = [record.name for record in self.records]
        suggestions = get_close_matches(raw, names, n=5, cutoff=0.25)
        if contains:
            suggestions = [record.name for record in contains[:5]]
        suffix = f" Suggestions: {', '.join(suggestions)}" if suggestions else ""
        raise ValueError(f"Species not found or ambiguous: {raw}.{suffix}")


def _normalize_vector(values):
    total = sum(values)
    if total <= 0:
        return [1.0 / 64.0] * 64
    return [value / total for value in values]
