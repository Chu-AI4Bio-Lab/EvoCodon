import re
from dataclasses import dataclass


STANDARD_GENETIC_CODE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AA_TO_CODONS = {}
for _codon, _aa in STANDARD_GENETIC_CODE.items():
    AA_TO_CODONS.setdefault(_aa, []).append(_codon)

STOP_CODONS = tuple(AA_TO_CODONS["*"])
VALID_AMINO_ACIDS = set(AA_TO_CODONS)
VALID_BASES = set("ACGT")


@dataclass
class CdsRecord:
    name: str
    cds: str


def normalize_protein(sequence: str, add_terminal_stop: bool = True) -> str:
    protein = re.sub(r"\s+", "", sequence or "").upper()
    if not protein:
        raise ValueError("Protein sequence is empty.")

    invalid = sorted(set(protein) - VALID_AMINO_ACIDS)
    if invalid:
        raise ValueError(f"Protein contains unsupported amino acid symbols: {', '.join(invalid)}")

    if "*" in protein[:-1]:
        raise ValueError("Protein contains an internal stop symbol. Only a terminal '*' is supported.")

    if add_terminal_stop and not protein.endswith("*"):
        protein += "*"

    return protein


def normalize_cds(sequence: str) -> str:
    cds = re.sub(r"[^A-Za-z]", "", sequence or "").upper().replace("U", "T")
    if not cds:
        raise ValueError("CDS sequence is empty.")
    invalid = sorted(set(cds) - VALID_BASES)
    if invalid:
        raise ValueError(f"CDS contains unsupported bases: {', '.join(invalid)}")
    if len(cds) % 3 != 0:
        raise ValueError(f"CDS length must be divisible by 3, got {len(cds)} nt.")
    return cds


def codons_from_cds(cds: str):
    cds = normalize_cds(cds)
    return [cds[i:i + 3] for i in range(0, len(cds), 3)]


def translate_cds(cds: str, add_terminal_stop: bool = True):
    codons = codons_from_cds(cds)
    amino_acids = []
    warnings = []

    for idx, codon in enumerate(codons):
        aa = STANDARD_GENETIC_CODE[codon]
        if aa == "*" and idx != len(codons) - 1:
            raise ValueError(f"CDS contains an internal stop codon at codon {idx + 1}: {codon}")
        amino_acids.append(aa)

    protein = "".join(amino_acids)
    has_terminal_stop = bool(codons and codons[-1] in STOP_CODONS)

    if add_terminal_stop and not protein.endswith("*"):
        protein += "*"
        warnings.append("Input CDS has no terminal stop codon; added '*' to the protein context for scoring.")

    return protein, {
        "codon_count": len(codons),
        "has_terminal_stop": has_terminal_stop,
        "warnings": warnings,
    }


def parse_cds_records(text: str):
    text = (text or "").strip()
    if not text:
        raise ValueError("No CDS input was provided.")

    if text.startswith(">"):
        records = []
        name = None
        chunks = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append(CdsRecord(name=name, cds=normalize_cds("".join(chunks))))
                name = line[1:].strip() or f"record_{len(records) + 1}"
                chunks = []
            else:
                chunks.append(line)
        if name is not None:
            records.append(CdsRecord(name=name, cds=normalize_cds("".join(chunks))))
        if not records:
            raise ValueError("No FASTA records were found.")
        return records

    records = []
    for idx, line in enumerate(x.strip() for x in text.splitlines() if x.strip()):
        records.append(CdsRecord(name=f"record_{idx + 1}", cds=normalize_cds(line)))
    return records
