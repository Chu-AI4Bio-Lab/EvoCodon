import pytest,torch
from types import SimpleNamespace
from evocodon.dpo.config import DPOConfig
from evocodon.dpo.trainer import DPOTrainer
def test_dpo_loss_formula():
    x=object.__new__(DPOTrainer); x.cfg=SimpleNamespace(beta=.2); loss,margin,acc=x._dpo_loss(torch.tensor([3.]),torch.tensor([1.]),torch.tensor([2.5]),torch.tensor([1.5])); assert margin.item()==pytest.approx(.2); assert acc.item()==1.0
def test_dpo_requires_provider():
    with pytest.raises(ValueError): DPOConfig().validate()
