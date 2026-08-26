# Dataset statistics

The manuscript-era pretraining corpus summary retained in this source release is:

- **11,241,860** CDS/protein records after ID-level deduplication.
- **14,438** unique species.
- **135,181** duplicate sequence-ID records removed when the two historical pretraining tables were merged.

The raw training tables are not bundled with the repository. To recompute basic
counts from compatible CSV files:

```bash
python statistics/pipeline/compute.py \
  --input /path/to/pretrain_short.csv \
  --input /path/to/pretrain_long.csv \
  --species-column Species \
  --cds-column CDS_Sequence \
  --output statistics/rerun/dataset_statistics.json
```

`dataset_summary.txt` is the retained historical text summary, not a newly rerun result.
