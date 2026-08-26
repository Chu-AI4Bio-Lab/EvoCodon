import argparse,torch.multiprocessing as mp
from evocodon.dpo.config import load_dpo_config
from evocodon.dpo.trainer import DPOTrainer
def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); a=p.parse_args(argv); mp.set_start_method('spawn',force=True); c=load_dpo_config(a.config); c.validate(); DPOTrainer(c).train()
if __name__=='__main__': main()
