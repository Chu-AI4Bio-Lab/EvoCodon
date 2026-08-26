import os
from dataclasses import dataclass, field, fields
from pathlib import Path
import torch
import yaml

@dataclass
class DataConfig:
    meta_data_path: str = ''
    data_root: str | None = None
    max_src_len: int = 1024
    max_tgt_len: int = 1024
    val_count: int = 256
    split_seed: int = 42

@dataclass
class ModelConfig:
    d_model: int = 256
    n_encoder_layers: int = 3
    n_decoder_layers: int = 3
    n_heads: int = 4
    mamba_d_state: int = 8
    mamba_expand: int = 2
    ffn_multiplier: int = 2
    dropout: float = 0.0
    encoder_vocab_size: int = 32
    decoder_vocab_size: int = 72
    max_tgt_len: int = 1024
    max_position_embeddings: int = 1024
    dtype: object = torch.bfloat16

@dataclass
class TrainConfig:
    output_dir: str = './runs/reference_pretrain'
    batch_size: int = 4
    epochs: int = 5
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    label_smoothing: float = 0.0
    optimizer: str = 'adamw'
    scheduler: str = 'none'
    warmup_steps: int = 0
    target_global_batch_size: int = 16
    val_steps: int = 500
    save_steps: int = 2000
    seed: int = 42
    num_workers: int = 4
    gpu_ids: str = '0'
    dist_backend: str = 'nccl'
    dist_timeout_min: int = 60
    init_checkpoint_path: str | None = None

@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def load(cls, path=None):
        target = path or os.environ.get('EVOCODON_PRETRAIN_CONFIG')
        if not target:
            return cls()
        raw = yaml.safe_load(Path(target).read_text()) or {}
        def make(tp, values):
            allowed = {item.name for item in fields(tp)}
            unknown = set(values) - allowed
            if unknown:
                raise ValueError(f'Unknown {tp.__name__} keys: {sorted(unknown)}')
            return tp(**values)
        cfg = cls(
            data=make(DataConfig, raw.get('data', {})),
            model=make(ModelConfig, raw.get('model', {})),
            train=make(TrainConfig, raw.get('train', {})),
        )
        dtype = raw.get('model', {}).get('dtype', 'bfloat16')
        if isinstance(dtype, str):
            cfg.model.dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}[dtype]
        return cfg
