import hashlib
from pathlib import Path

from evocodon.data.sequence import translate_cds
from evocodon.data.species import SpeciesLibrary
from evocodon.model.tokenizer import BioTokenizer


def test_tokenizer_ids_and_vocab_are_frozen():
    tokenizer = BioTokenizer()
    assert (tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.EOS_ID, tokenizer.UNK_ID) == (0, 1, 2, 3)
    assert tokenizer.enc_vocab_size == 32
    assert tokenizer.dec_vocab_size == 72
    assert tokenizer.dec_tok2id["AAA"] == 4
    assert tokenizer.dec_tok2id["TTT"] == 67


def test_strict_allowed_codons_translate_position_by_position():
    tokenizer = BioTokenizer()
    protein = "MKT*"
    for amino_acid, ids in zip(protein, tokenizer.allowed_codon_ids_for_protein(protein)):
        codons = [tokenizer.dec_id2tok[item] for item in ids]
        assert codons
        assert all(tokenizer.genetic_code[codon] == amino_acid for codon in codons)


def test_species_table_bytes_and_column_order_are_frozen():
    path = Path(__file__).parents[1] / "src/evocodon/resources/Species_Codon_Frequencies.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "6bbd7c781f457712fb1b8f031e6b4483598e7912d0177f820d9bba88c02b5b2e"
    library = SpeciesLibrary(path)
    assert library.codon_columns[:4] == ["TTT", "TTC", "TTA", "TTG"]
    assert library.codon_columns[-4:] == ["GGT", "GGC", "GGA", "GGG"]
    assert len(library.codon_columns) == 64


def test_reference_translation():
    assert translate_cds("ATGAAAACCTAA", add_terminal_stop=True)[0] == "MKT*"
