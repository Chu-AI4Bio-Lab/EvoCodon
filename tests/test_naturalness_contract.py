import torch

from evocodon.api.client import EvoCodon


def test_scientific_mask_excludes_all_special_tokens():
    api = object.__new__(EvoCodon)
    api.tokenizer = type("T", (), {"PAD_ID": 0, "BOS_ID": 1, "EOS_ID": 2})()
    ids = torch.tensor([[1, 9, 10, 2, 0]])
    assert api._biological_mask(ids).tolist() == [[False, True, True, False, False]]


def test_masked_mean():
    values = torch.tensor([[[100.0], [2.0], [4.0], [100.0]]])
    mask = torch.tensor([[False, True, True, False]])
    assert EvoCodon._masked_mean(values, mask).item() == 3.0
