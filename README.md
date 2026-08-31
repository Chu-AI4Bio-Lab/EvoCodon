# EvoCodon

**Rhythm-aware coding sequence design via preference-optimized state-space models**

EvoCodon is a species-conditioned coding-sequence framework for amino-acid-preserving CDS generation, representation learning, codon-rhythm harmonization, and preference-guided sequence optimization. The repository provides a configurable reference state-space model, training utilities, biological metrics, ReST profile interfaces, and an extensible asynchronous DPO framework.

## Highlights

- Protein-to-CDS state-space modeling with protein-memory cross-attention.
- Species conditioning through codon-frequency usage (CFU) vectors.
- Strict synonymous generation preserving the encoded protein.
- Naturalness scoring and protein/CDS embedding extraction.
- CAI, MFE/nt, CSC, GC and `%MinMax` profile utilities.
- ReST profile evaluation through a pluggable optimizer interface.
- Asynchronous DPO through a user-defined `PreferenceProvider`.
- Generic protein/CDS/species preprocessing and aggregate corpus statistics.

## Installation

```bash
git clone https://github.com/Chu-AI4Bio-Lab/EvoCodon.git
cd EvoCodon
pip install -e .
```

## Quick inference

```python
from evocodon import EvoCodon
model = EvoCodon(checkpoint='/path/to/checkpoint.pt', device='cuda:0')
cds = model.generate(protein='MKTFFVLLL', species='Homo sapiens', temperature=0.8)
print(cds)
```

Naturalness and embedding extraction are available through `model.naturalness(...)` and `model.embedding(...)`.

## Architecture

```text
Protein tokens + species CFU
              │
              ▼
  bidirectional state-space encoder
              │
              ▼
        protein memory
              │
              ▼
 autoregressive codon decoder
      + cross-attention
              │
              ▼
 strict synonymous constraint
              │
              ▼
              CDS
```

See [Architecture](docs/architecture.md), [Training](docs/training.md), [Inference](docs/inference.md), [ReST](docs/rest.md), [DPO](docs/dpo.md), and [Data](docs/data.md).

## Reference pretraining

```bash
torchrun --nproc_per_node=1 -m evocodon.training.entrypoint --config configs/pretrain_public.yaml
```

The example configuration is intentionally compact and intended for custom experiments.

## ReST codon harmonization

ReST represents harmonization as preservation of a source-species `%MinMax` rhythm under a target-host codon-usage context. A `ReSTOptimizer` proposes synonymous sequences, while the package evaluates their profile agreement.

## DPO framework

The DPO package exposes actor-learner infrastructure and the standard DPO objective. Candidate generation, scoring, filtering and chosen/rejected construction are supplied through a `PreferenceProvider`.

## Data

The preprocessing interface accepts `Species`, `Protein_Sequence`, and `CDS_Sequence`. Aggregate dataset statistics are provided under `statistics/`.

## Citation

> **EvoCodon: Rhythm-aware coding sequence design via preference-optimized state-space models**
> Yao Xuan, Sikang Chen, Yiping Liu, Xiucai Ye*, Yanyi Chu*, Xiangxiang Zeng*

```bibtex
@misc{xuan2026evocodon,
  title   = {EvoCodon enables host-controllable and rhythm-aware coding sequence design with proportional increases in protein expression and activity},
  author  = {Xuan, Yao and Zhang, Huayang and Zhao, Ying and Chen, Sikang and Liu, Yiping and Yan, Zhihao and Ge, Yuli and Tang, Junjie and Xie, Zongyu and Ji, Yutong and Li, Kun and Liu, Jizhou and Luo, Yuxuan and Ye, Xiucai and Chu, Yanyi and Zeng, Xiangxiang},
  year    = {2026},
  note    = {Manuscript},
  url     = {https://github.com/Chu-AI4Bio-Lab/EvoCodon}
}
```

## License

See [LICENSE](LICENSE).
