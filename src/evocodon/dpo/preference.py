from dataclasses import dataclass
from typing import Protocol
import torch

@dataclass
class PreferencePair:
    src_ids: torch.Tensor
    species_vector: torch.Tensor
    chosen_ids: torch.Tensor
    rejected_ids: torch.Tensor

class PreferenceProvider(Protocol):
    def build_pairs(self,*,policy_model,tokenizer,record,device)->list[PreferencePair]: ...

def load_provider(module_name,class_name,kwargs=None):
    if not module_name or not class_name: raise ValueError('provider_module and provider_class are required')
    import importlib
    return getattr(importlib.import_module(module_name),class_name)(**(kwargs or {}))
