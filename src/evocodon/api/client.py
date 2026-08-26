"""Local inference API for CDS generation, scoring, and representation extraction."""

from dataclasses import asdict
from pathlib import Path

import torch

from evocodon.data.sequence import normalize_cds, normalize_protein, translate_cds
from evocodon.data.species import SpeciesLibrary
from evocodon.inference.runtime import ModelRuntime
from evocodon.metrics.cds import MetricsCalculator


class EvoCodon:
    """Local API for generation, scoring and embedding extraction."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "auto",
        *,
        model_label: str = "custom",
        species_table_path: str | Path | None = None,
        csc_table_path: str | Path | None = None,
        expected_sha256: str | None = None,
        verify_checksum: bool = False,
    ):
        self.runtime = ModelRuntime(
            checkpoint=checkpoint,
            device=device,
            model_label=model_label,
            expected_sha256=expected_sha256,
            verify_checksum=verify_checksum,
        )
        self.model = self.runtime.model
        self.tokenizer = self.runtime.tokenizer
        self.device = self.runtime.device
        self.model_label = model_label
        self.species_library = SpeciesLibrary(species_table_path) if species_table_path else SpeciesLibrary()
        self.metrics = MetricsCalculator(csc_table_path) if csc_table_path else MetricsCalculator()
        self.load_report = asdict(self.runtime.load_report)

    def resolve_species(self, species):
        if species is None:
            raise ValueError("species is required because EvoCodon is species-conditioned")
        return self.species_library.resolve(species)

    def generate(
        self,
        protein: str,
        species,
        temperature: float = 0.0,
        constraint_policy: str = "strict_synonymous",
    ) -> str:
        if constraint_policy == "unconstrained":
            raise ValueError("Unconstrained generation is not a supported public CDS path")
        protein = normalize_protein(protein, add_terminal_stop=True)
        record = self.resolve_species(species)
        src = torch.tensor(
            [[self.tokenizer.BOS_ID] + self.tokenizer.encode_protein(protein) + [self.tokenizer.EOS_ID]],
            dtype=torch.long,
            device=self.device,
        )
        vec = torch.tensor([record.vector], dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            ids = self.model.generate(
                src,
                vec,
                max_new_tokens=len(protein),
                use_constraints=True,
                temperature=temperature,
                constraint_policy=constraint_policy,
            )
        cds = self.tokenizer.decode_cds(ids[0].detach().cpu().tolist())
        if constraint_policy == "strict_synonymous":
            translated, _ = translate_cds(cds, add_terminal_stop=True)
            if translated != protein:
                raise RuntimeError(
                    f"Synonymous decoding invariant failed: expected {protein}, got {translated}"
                )
        return cds

    def naturalness(self, protein: str, cds: str, species) -> dict:
        _, _, record, src, tgt, vec = self._inputs(protein, cds, species)
        with torch.inference_mode():
            logits, _ = self._decode(src, tgt, vec)
            shift_logits = logits[:, :-1].contiguous()
            labels = tgt[:, 1:].contiguous()
            losses = torch.nn.functional.cross_entropy(
                shift_logits.transpose(1, 2), labels, reduction="none"
            )
            valid = (
                (labels != self.tokenizer.PAD_ID)
                & (labels != self.tokenizer.BOS_ID)
                & (labels != self.tokenizer.EOS_ID)
            )
            lengths = valid.sum(1).clamp(min=1)
            loss_sum = (losses * valid).sum(1)
            avg_logprob = -loss_sum / lengths
        return {
            "model_label": self.model_label,
            "species": record.name,
            "cds_ppl": float(torch.exp(-avg_logprob)[0]),
            "cds_model_score_ms": float((-loss_sum)[0]),
            "cds_avg_logprob": float(avg_logprob[0]),
            "naturalness_score": float(torch.exp(avg_logprob)[0]),
            "cds_valid_token_count": int(lengths[0]),
        }

    def embedding(self, protein: str, cds: str, species, pooling: str = "scientific") -> dict:
        """Return separate protein and teacher-forced CDS embeddings."""
        if pooling not in {"scientific", "legacy_generic"}:
            raise ValueError("pooling must be scientific or legacy_generic")
        _, _, record, src, tgt, vec = self._inputs(protein, cds, species)
        with torch.inference_mode():
            _, (memory, decoded) = self._decode(src, tgt, vec)
        if pooling == "scientific":
            src_mask = self._biological_mask(src)
            tgt_mask = self._biological_mask(tgt)
        else:
            src_mask = src != self.tokenizer.PAD_ID
            tgt_mask = tgt != self.tokenizer.PAD_ID
        protein_embedding = self._masked_mean(memory, src_mask)[0].float().cpu().tolist()
        cds_embedding = self._masked_mean(decoded, tgt_mask)[0].float().cpu().tolist()
        return {
            "model_label": self.model_label,
            "species": record.name,
            "pooling": pooling,
            "protein_embedding": protein_embedding,
            "cds_embedding": cds_embedding,
        }

    def score_cds(
        self,
        protein: str,
        cds: str,
        species,
        csc_column: str = "mean_experimental",
    ) -> dict:
        record = self.resolve_species(species)
        result = self.metrics.evaluate_cds(
            normalize_cds(cds),
            record,
            protein_seq=normalize_protein(protein, add_terminal_stop=True),
            csc_column=csc_column,
        )
        result.update(self.naturalness(protein, cds, record))
        return result

    def _inputs(self, protein, cds, species):
        protein = normalize_protein(protein, add_terminal_stop=True)
        cds = normalize_cds(cds)
        translated, _ = translate_cds(cds, add_terminal_stop=True)
        if translated != protein:
            raise ValueError(f"CDS translates to {translated}, not the supplied protein {protein}")
        record = self.resolve_species(species)
        src = torch.tensor(
            [[self.tokenizer.BOS_ID] + self.tokenizer.encode_protein(protein) + [self.tokenizer.EOS_ID]],
            dtype=torch.long,
            device=self.device,
        )
        tgt = torch.tensor(
            [[self.tokenizer.BOS_ID] + self.tokenizer.encode_cds(cds) + [self.tokenizer.EOS_ID]],
            dtype=torch.long,
            device=self.device,
        )
        vec = torch.tensor([record.vector], dtype=torch.float32, device=self.device)
        return protein, cds, record, src, tgt, vec

    def _decode(self, src, tgt, vec):
        memory = self.model.encode(src, vec)
        pos = torch.arange(tgt.size(1), device=self.device).unsqueeze(0)
        decoded = self.model.dec_embedding(tgt) + self.model.pos_encoding(pos)
        for layer in self.model.decoder_layers:
            decoded = layer(decoded, memory, memory_mask=(src == self.tokenizer.PAD_ID))
        decoded = self.model.dec_norm(decoded)
        return self.model.lm_head(decoded), (memory, decoded)

    def _biological_mask(self, ids):
        return (
            (ids != self.tokenizer.PAD_ID)
            & (ids != self.tokenizer.BOS_ID)
            & (ids != self.tokenizer.EOS_ID)
        )

    @staticmethod
    def _masked_mean(values, mask):
        weights = mask.unsqueeze(-1).to(values.dtype)
        return (values * weights).sum(1) / weights.sum(1).clamp(min=1)
