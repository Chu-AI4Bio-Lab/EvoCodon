import csv
import math
from pathlib import Path

from evocodon.data.sequence import AA_TO_CODONS, STANDARD_GENETIC_CODE, codons_from_cds, translate_cds
from evocodon.data.species import RESOURCE_ROOT


DEFAULT_CSC_TABLE = RESOURCE_ROOT / "csc_table.csv"
CSC_EXCLUDED_COLUMNS = {"codon", "Name", "genome", "transcriptome"}


class MetricsCalculator:
    def __init__(self, csc_table_path=DEFAULT_CSC_TABLE):
        self.csc_table_path = Path(csc_table_path)
        self.csc_rows = {}
        self.csc_columns = []
        self.experimental_csc_columns = []
        self._load_csc_table()

    def _load_csc_table(self):
        if not self.csc_table_path.exists():
            return

        with self.csc_table_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                return
            self.csc_columns = [col for col in reader.fieldnames if col not in {"codon", "Name"}]
            self.experimental_csc_columns = [col for col in reader.fieldnames if col not in CSC_EXCLUDED_COLUMNS]
            for row in reader:
                codon = row["codon"].upper().replace("U", "T")
                self.csc_rows[codon] = row

    def evaluate_cds(self, cds, species_record, naturalness=None, protein_seq=None, csc_column="mean_experimental"):
        codons = codons_from_cds(cds)
        translated_protein, translation_info = translate_cds(cds, add_terminal_stop=True)
        protein = protein_seq or translated_protein
        mfe, structure, mfe_warning = calculate_mfe(cds)
        warnings = list(translation_info["warnings"])
        if mfe_warning:
            warnings.append(mfe_warning)

        return {
            "species": species_record.name,
            "protein": protein,
            "protein_length_aa": len(protein.rstrip("*")),
            "cds": cds,
            "cds_length_nt": len(cds),
            "codon_count": len(codons),
            "has_terminal_stop": translation_info["has_terminal_stop"],
            "gc_percent": gc_percent(cds),
            "cai": calculate_cai(codons, species_record.frequencies),
            "mfe": mfe,
            "mfe_per_nt": mfe / len(cds) if mfe is not None and cds else None,
            "mfe_structure": structure,
            "csc": self.calculate_csc(codons, csc_column=csc_column),
            "naturalness_score": naturalness,
            "warnings": warnings,
        }

    def calculate_csc(self, codons, csc_column="mean_experimental"):
        values = []
        for codon in codons:
            if STANDARD_GENETIC_CODE[codon] == "*":
                continue
            row = self.csc_rows.get(codon)
            if not row:
                continue
            if csc_column == "mean_experimental":
                columns = self.experimental_csc_columns
                codon_values = [float(row[col]) for col in columns if row.get(col) not in (None, "")]
                if codon_values:
                    values.append(sum(codon_values) / len(codon_values))
            else:
                if csc_column not in self.csc_columns:
                    raise ValueError(
                        f"Unknown CSC column '{csc_column}'. Available columns: {', '.join(self.csc_columns)}"
                    )
                values.append(float(row[csc_column]))
        return sum(values) / len(values) if values else None


def gc_percent(cds):
    gc = cds.count("G") + cds.count("C")
    return 100.0 * gc / len(cds) if cds else None


def calculate_cai(codons, frequencies):
    weights = {}
    for amino_acid, synonyms in AA_TO_CODONS.items():
        if amino_acid == "*":
            continue
        max_frequency = max(float(frequencies.get(codon, 0.0)) for codon in synonyms)
        if max_frequency <= 0:
            max_frequency = 1.0
        for codon in synonyms:
            weights[codon] = max(float(frequencies.get(codon, 0.0)) / max_frequency, 1e-6)

    log_weights = []
    for codon in codons:
        if STANDARD_GENETIC_CODE[codon] == "*":
            continue
        log_weights.append(math.log(weights[codon]))

    return math.exp(sum(log_weights) / len(log_weights)) if log_weights else None


def calculate_mfe(cds):
    try:
        import RNA
    except ImportError:
        return None, None, "ViennaRNA Python package is unavailable; MFE/n was not computed."

    rna = cds.replace("T", "U")
    structure, mfe = RNA.fold(rna)
    return float(mfe), structure, None
