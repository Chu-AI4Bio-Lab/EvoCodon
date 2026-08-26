import pytest
import torch
from evocodon.api.client import EvoCodon
from evocodon.model.architecture import ConstraintLayer
from evocodon.model.tokenizer import BioTokenizer

def test_strict_methionine_constraint_is_atg_only():
    tokenizer = BioTokenizer()
    layer = ConstraintLayer(tokenizer)
    mask = layer.get_mask_for_batch(torch.tensor([[tokenizer.enc_tok2id['M']]]))[0, 0]
    allowed = set((mask == 0).nonzero().flatten().tolist())
    assert allowed == {tokenizer.dec_tok2id['ATG']}

def test_public_api_rejects_unconstrained_generation_before_model_use():
    api = object.__new__(EvoCodon)
    with pytest.raises(ValueError, match='Unconstrained'):
        api.generate('M', 'Homo sapiens', constraint_policy='unconstrained')
