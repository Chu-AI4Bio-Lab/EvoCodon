import os,math
from pathlib import Path
import torch,torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,DistributedSampler
from evocodon.data.memmap import collate_fn
class BioTrainer:
    def __init__(self,model,train_dataset,val_dataset,app_config,tokenizer,grad_accum_steps=1):
        self.cfg=app_config; self.tokenizer=tokenizer; self.grad_accum_steps=max(1,int(grad_accum_steps)); self.rank=int(os.environ.get('RANK',0)); self.local_rank=int(os.environ.get('LOCAL_RANK',0)); self.world=int(os.environ.get('WORLD_SIZE',1)); self.main=self.rank==0; self.device=torch.device(f'cuda:{self.local_rank}'); torch.cuda.set_device(self.device)
        if self.world>1 and not dist.is_initialized(): dist.init_process_group(backend=self.cfg.train.dist_backend)
        self.model=model.to(self.device); self.model=DDP(self.model,device_ids=[self.local_rank]) if self.world>1 else self.model
        self.train_loader=self._loader(train_dataset,True); self.val_loader=self._loader(val_dataset,False); self.opt=torch.optim.AdamW(self.model.parameters(),lr=self.cfg.train.learning_rate,weight_decay=self.cfg.train.weight_decay); self.lossfn=torch.nn.CrossEntropyLoss(ignore_index=tokenizer.PAD_ID,label_smoothing=self.cfg.train.label_smoothing); self.step=0
        if self.main: Path(self.cfg.train.output_dir).mkdir(parents=True,exist_ok=True)
    def _loader(self,ds,shuffle):
        s=DistributedSampler(ds,num_replicas=self.world,rank=self.rank,shuffle=shuffle); return DataLoader(ds,batch_size=self.cfg.train.batch_size,sampler=s,num_workers=self.cfg.train.num_workers,pin_memory=True,collate_fn=collate_fn)
    def _loss(self,src,tgt,vec):
        logits=self.model(src,tgt[:,:-1],vec); return self.lossfn(logits.reshape(-1,logits.size(-1)),tgt[:,1:].reshape(-1))
    def validate_loss(self):
        self.model.eval(); vals=[]
        with torch.no_grad():
            for s,t,v in self.val_loader: vals.append(self._loss(s.to(self.device),t.to(self.device),v.to(self.device)).detach())
        self.model.train(); return float(torch.stack(vals).mean().cpu()) if vals else float('nan')
    def cleanup(self):
        if self.world>1 and dist.is_initialized(): dist.destroy_process_group()
class AccumulationBioTrainer(BioTrainer):
    def train(self):
        self.model.train(); self.opt.zero_grad(set_to_none=True)
        for epoch in range(self.cfg.train.epochs):
            if hasattr(self.train_loader.sampler,'set_epoch'): self.train_loader.sampler.set_epoch(epoch)
            pending=0
            for i,(s,t,v) in enumerate(self.train_loader,1):
                loss=self._loss(s.to(self.device),t.to(self.device),v.to(self.device))/self.grad_accum_steps; loss.backward(); pending=1
                if pending<self.grad_accum_steps and i<len(self.train_loader): continue
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0); self.opt.step(); self.opt.zero_grad(set_to_none=True); pending=0; self.step=1
                if self.step%self.cfg.train.val_steps==0: val=self.validate_loss(); print(f'step={self.step} val_loss={val:.6f}') if self.main else None
                if self.main and self.step%self.cfg.train.save_steps==0: torch.save({'model_state':(self.model.module if isinstance(self.model,DDP) else self.model).state_dict(),'step':self.step},Path(self.cfg.train.output_dir)/f'checkpoint_{self.step}.pt')
