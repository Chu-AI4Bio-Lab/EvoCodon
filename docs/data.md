# Data

The generic preprocessing contract uses `Species`, `Protein_Sequence`, and `CDS_Sequence`, validates translation consistency, resolves species against the supplied CFU table, tokenizes sequences and serializes memmaps.

Source collection, deduplication, balancing, fallback policies, quality filtering and corpus mixture construction are independent data-engineering choices. Aggregate corpus statistics are provided under `statistics/`.
