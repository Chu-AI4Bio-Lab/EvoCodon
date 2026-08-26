import os
from dataclasses import dataclass,field,fields
from pathlib import Path
import torch,yaml

@dataclass
class DPOConfig:
    actor_gpus:list[int]=field(default_factory=lambda:[0]); learner_gpu:int=1
    data_queue_max_size:int=256; sync_weight_steps:int=100
    sft_checkpoint_path:str=''; policy_checkpoint_path:str|None=None; output_dir:str='./runs/dpo'
    train_csv_path:str=''; codon_usage_path:str=''
    provider_module:str=''; provider_class:str=''; provider_kwargs:dict=field(default_factory=dict)
    beta:float|None=None; learning_rate:float|None=None; weight_decay:float=0.0
    batch_size:int|None=None; max_steps:int|None=None; gradient_clip:float=1.0
    length_normalization:bool=False; log_steps:int=20; save_steps:int=500; dtype:object=torch.bfloat16; seed:int=42
    d_model:int=256; n_encoder_layers:int=3; n_decoder_layers:int=3; n_heads:int=4
    mamba_d_state:int=8; mamba_expand:int=2; ffn_multiplier:int=2; max_decode_len:int=1024
    def validate(self):
        req={'sft_checkpoint_path':self.sft_checkpoint_path,'train_csv_path':self.train_csv_path,'codon_usage_path':self.codon_usage_path,'provider_module':self.provider_module,'provider_class':self.provider_class,'beta':self.beta,'learning_rate':self.learning_rate,'batch_size':self.batch_size,'max_steps':self.max_steps}
        missing=[k for k,v in req.items() if v in (None,'')]
        if missing: raise ValueError('Incomplete DPO configuration: '+', '.join(sorted(missing)))

def load_dpo_config(path):
    raw=yaml.safe_load(Path(path).read_text()) or {}; allowed={f.name for f in fields(DPOConfig)}; unknown=set(raw)-allowed
    if unknown: raise ValueError(f'Unknown DPO config keys: {sorted(unknown)}')
    def ex(v):
        if isinstance(v,str): return os.path.expandvars(v)
        if isinstance(v,dict): return {k:ex(x) for k,x in v.items()}
        if isinstance(v,list): return [ex(x) for x in v]
        return v
    raw=ex(raw); cfg=DPOConfig(**raw)
    if isinstance(raw.get('dtype'),str): cfg.dtype={'bfloat16':torch.bfloat16,'float16':torch.float16,'float32':torch.float32}[raw['dtype']]
    return cfg
