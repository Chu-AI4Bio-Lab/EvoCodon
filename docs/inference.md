# Inference

`evocodon.api.EvoCodon` provides checkpoint-based generation, Naturalness scoring, embedding extraction and biological metrics for architecture-compatible models. Public generation uses strict synonymous constraints. Naturalness is derived from average teacher-forced codon log probability; embedding extraction returns protein and CDS representations with configurable pooling.
