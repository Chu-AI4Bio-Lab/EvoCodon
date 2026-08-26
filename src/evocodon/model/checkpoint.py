import glob
import os
import re
from typing import Dict, Tuple

import torch


def _torch_load(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def extract_state_dict(checkpoint) -> Dict[str, torch.Tensor]:
    state_dict = checkpoint.get("model_state", checkpoint)
    return {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def infer_max_position_embeddings(state_dict: Dict[str, torch.Tensor], default: int = 4096) -> int:
    pos_weight = state_dict.get("pos_encoding.weight")
    if pos_weight is None:
        return default
    return int(pos_weight.shape[0])


def adapt_positional_embedding(model, state_dict: Dict[str, torch.Tensor], noise_std: float = 0.002):
    pos_key = "pos_encoding.weight"
    if pos_key not in state_dict:
        return state_dict

    target_weight = model.pos_encoding.weight.detach()
    source_weight = state_dict[pos_key]

    if tuple(source_weight.shape) == tuple(target_weight.shape):
        return state_dict

    adapted = target_weight.clone()
    copy_len = min(source_weight.shape[0], target_weight.shape[0])
    adapted[:copy_len] = source_weight[:copy_len].to(device=adapted.device, dtype=adapted.dtype)

    if copy_len < target_weight.shape[0]:
        last_valid = adapted[copy_len - 1].unsqueeze(0)
        tail_shape = (target_weight.shape[0] - copy_len, target_weight.shape[1])
        noise = torch.normal(
            mean=0.0,
            std=noise_std,
            size=tail_shape,
            device=adapted.device,
            dtype=adapted.dtype,
        )
        adapted[copy_len:] = last_valid + noise

    new_state_dict = dict(state_dict)
    new_state_dict[pos_key] = adapted
    return new_state_dict


def load_model_state(model, checkpoint_path: str, map_location="cpu", strict: bool = False) -> Tuple[object, dict]:
    checkpoint = _torch_load(checkpoint_path, map_location=map_location)
    state_dict = adapt_positional_embedding(model, extract_state_dict(checkpoint))
    load_result = model.load_state_dict(state_dict, strict=strict)
    return load_result, checkpoint


def find_latest_checkpoint(output_dir: str):
    latest_path = os.path.join(output_dir, "ckpt_latest.pt")
    if os.path.exists(latest_path):
        return latest_path

    checkpoint_paths = glob.glob(os.path.join(output_dir, "ckpt_step_*.pt"))
    if not checkpoint_paths:
        return None

    def _extract_step(path: str) -> int:
        match = re.search(r"ckpt_step_(\d+)\.pt$", os.path.basename(path))
        return int(match.group(1)) if match else -1

    checkpoint_paths.sort(key=_extract_step)
    return checkpoint_paths[-1]
