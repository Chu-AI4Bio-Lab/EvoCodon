# Architecture

EvoCodon models a CDS conditionally on the encoded protein sequence and a species-level codon-frequency context. The reference implementation exposes four ideas: a bidirectional state-space protein encoder, learned species conditioning, an autoregressive state-space codon decoder with protein-memory cross-attention, and strict synonymous constraints.

The implementation is deliberately configurable; the compact defaults are intended for development and method exploration rather than as a frozen hosted-model configuration.
