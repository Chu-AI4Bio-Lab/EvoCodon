import argparse
import math
import os
import random
import torch
from torch.utils.data import Subset
from evocodon.data.memmap import MemmapDataset
from evocodon.model.architecture import MambaSeq2Seq
from evocodon.model.checkpoint import load_model_state
from evocodon.model.tokenizer import BioTokenizer
from evocodon.training.config import AppConfig
from evocodon.training.trainer import AccumulationBioTrainer

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args(argv)
    cfg = AppConfig.load(args.config)
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.train.gpu_ids
    random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    tokenizer = BioTokenizer()
    cfg.model.encoder_vocab_size = tokenizer.enc_vocab_size
    cfg.model.decoder_vocab_size = tokenizer.dec_vocab_size
    cfg.model.max_position_embeddings = max(cfg.data.max_src_len, cfg.data.max_tgt_len)
    metadata = torch.load(cfg.data.meta_data_path, weights_only=False)
    dataset = MemmapDataset(metadata, data_dir=cfg.data.data_root)
    indices = list(range(len(dataset)))
    random.Random(cfg.data.split_seed).shuffle(indices)
    val_count = max(1, min(cfg.data.val_count, len(indices) - 1))
    val_dataset = Subset(dataset, indices[:val_count])
    train_dataset = Subset(dataset, indices[val_count:])
    model = MambaSeq2Seq(cfg.model, tokenizer)
    if cfg.train.init_checkpoint_path:
        load_model_state(model, cfg.train.init_checkpoint_path, strict=False)
    world_size = max(1, int(os.environ.get('WORLD_SIZE', 1)))
    accumulation = max(1, math.ceil(cfg.train.target_global_batch_size / (cfg.train.batch_size * world_size)))
    trainer = AccumulationBioTrainer(model, train_dataset, val_dataset, cfg, tokenizer, grad_accum_steps=accumulation)
    try:
        trainer.train()
    finally:
        trainer.cleanup()

if __name__ == '__main__':
    main()
