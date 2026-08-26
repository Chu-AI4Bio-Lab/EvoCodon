# Training

`evocodon.training` provides a configurable teacher-forced protein-to-CDS training framework with DDP, mixed precision, gradient accumulation, validation and checkpointing. Model capacity, optimizer settings, schedule, batch size, training duration, initialization and corpus mixture are experiment inputs. `configs/pretrain_public.yaml` is a compact reference configuration.
