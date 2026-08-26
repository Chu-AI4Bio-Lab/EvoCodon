"""Checkpoint-based inference runtime for the public EvoCodon architecture."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch

from evocodon.model.architecture import MambaSeq2Seq
from evocodon.model.checkpoint import extract_state_dict, infer_max_position_embeddings
from evocodon.model.config import ModelConfig
from evocodon.model.tokenizer import BioTokenizer


@dataclass(frozen=True)
class LoadReport:
    model_label: str
    checkpoint: str
    expected_sha256: str | None
    actual_sha256: str | None
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    device: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRuntime:
    """Load an explicit architecture-compatible checkpoint from a local path."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "auto",
        *,
        model_label: str = "custom",
        expected_sha256: str | None = None,
        verify_checksum: bool = False,
    ):
        checkpoint_path = Path(checkpoint).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        self.model_label = str(model_label)
        self.device = self._resolve_device(device)
        self.tokenizer = BioTokenizer()

        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = extract_state_dict(payload)
        config = ModelConfig(
            encoder_vocab_size=self.tokenizer.enc_vocab_size,
            decoder_vocab_size=self.tokenizer.dec_vocab_size,
            max_position_embeddings=infer_max_position_embeddings(state),
        )
        self.model = MambaSeq2Seq(config, self.tokenizer)
        result = self.model.load_state_dict(state, strict=False)
        missing = tuple(result.missing_keys)
        unexpected = tuple(result.unexpected_keys)
        if missing or unexpected:
            raise RuntimeError(
                "Checkpoint is not architecture-compatible: "
                f"missing={list(missing)}, unexpected={list(unexpected)}"
            )

        actual = None
        if verify_checksum or expected_sha256:
            actual = sha256_file(checkpoint_path)
        if expected_sha256 and actual != expected_sha256:
            raise RuntimeError(
                f"SHA256 mismatch for {checkpoint_path}: expected {expected_sha256}, got {actual}"
            )

        self.model.to(self.device).eval()
        self.load_report = LoadReport(
            model_label=self.model_label,
            checkpoint=str(checkpoint_path),
            expected_sha256=expected_sha256,
            actual_sha256=actual,
            missing_keys=missing,
            unexpected_keys=unexpected,
            device=str(self.device),
        )

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device in {"auto", None}:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device(device)
