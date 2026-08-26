from dataclasses import dataclass

@dataclass
class ModelConfig:
    """Configuration for the public EvoCodon reference architecture."""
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
    dtype: object = None
