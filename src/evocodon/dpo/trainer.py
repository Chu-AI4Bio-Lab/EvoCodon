"""Asynchronous DPO learner with externally supplied preference construction."""
import csv,os,queue,random
from pathlib import Path
import pandas as pd, torch, torch.nn.functional as F, torch.multiprocessing as mp
from evocodon.dpo.preference import PreferencePair,load_provider
from evocodon.model.architecture import MambaSeq2Seq
from evocodon.model.config import ModelConfig
from evocodon.model.tokenizer import BioTokenizer

def _state(path,device):
    x=torch.load(path,map_location=device,weights_only=False); x=x.get('model_state',x)
    return {k[7:] if k.startswith('module.') else k:v for k,v in x.items()}

def _model_cfg(cfg,t):
    return ModelConfig(d_model=cfg.d_model,n_encoder_layers=cfg.n_encoder_layers,n_decoder_layers=cfg.n_decoder_layers,n_heads=cfg.n_heads,mamba_d_state=cfg.mamba_d_state,mamba_expand=cfg.mamba_expand,ffn_multiplier=cfg.ffn_multiplier,encoder_vocab_size=t.enc_vocab_size,decoder_vocab_size=t.dec_vocab_size,max_tgt_len=cfg.max_decode_len,max_position_embeddings=cfg.max_decode_len,dtype=cfg.dtype)

def _records(path,t,species,max_len):
    f=pd.read_csv(path); out=[]
    for _,r in f.iterrows():
        p=str(r['Protein_Sequence']).strip(); s=str(r['Species']).strip(); v=species.get(s) or species.get(s.lower())
        if v is None or len(p.rstrip('*'))>max_len: continue
        ids=torch.tensor([t.BOS_ID]+t.encode_protein(p)+[t.EOS_ID])
        out.append({'protein_seq':p,'species':s,'src_ids':ids,'species_vector':torch.tensor(v,dtype=torch.float32)})
    if not out: raise ValueError('No valid DPO records')
    return out

def actor_worker(actor_id,gpu_id,cfg,data_queue,sync_counter,stop_event,sync_path):
    device=torch.device(f'cuda:{gpu_id}'); torch.cuda.set_device(device); t=BioTokenizer(); species,_=t.load_species_vectors(cfg.codon_usage_path)
    records=_records(cfg.train_csv_path,t,species,cfg.max_decode_len); model=MambaSeq2Seq(_model_cfg(cfg,t),t).to(device=device,dtype=cfg.dtype)
    model.load_state_dict(_state(cfg.policy_checkpoint_path or cfg.sft_checkpoint_path,device),strict=False)
    provider=load_provider(cfg.provider_module,cfg.provider_class,cfg.provider_kwargs); version=0; rng=random.Random(cfg.seed+actor_id)
    while not stop_event.is_set():
        if sync_counter.value>version:
            try: model.load_state_dict(torch.load(sync_path,map_location=device,weights_only=False),strict=False); version=sync_counter.value
            except Exception: pass
        for pair in provider.build_pairs(policy_model=model,tokenizer=t,record=rng.choice(records),device=device) or []:
            if not isinstance(pair,PreferencePair): raise TypeError('PreferenceProvider must return PreferencePair objects')
            payload=(pair.src_ids.cpu(),pair.species_vector.cpu(),pair.chosen_ids.cpu(),pair.rejected_ids.cpu())
            while not stop_event.is_set():
                try: data_queue.put(payload,timeout=1); break
                except queue.Full: pass

class DPOTrainer:
    def __init__(self,config): config.validate(); self.cfg=config; self.tokenizer=BioTokenizer(); Path(config.output_dir).mkdir(parents=True,exist_ok=True); self.sync_path=str(Path(config.output_dir)/'policy_sync.pt')
    def _collate(self,batch,device):
        pad=self.tokenizer.PAD_ID; sl=max(x[0].size(0) for x in batch); tl=max(max(x[2].size(0),x[3].size(0)) for x in batch); b=len(batch)
        src=torch.full((b,sl),pad); ch=torch.full((b,tl),pad); rj=torch.full((b,tl),pad); vec=torch.stack([x[1] for x in batch])
        for i,(s,_,c,r) in enumerate(batch): src[i,:s.size(0)]=s; ch[i,:c.size(0)]=c; rj[i,:r.size(0)]=r
        return src.long().to(device),vec.to(device),ch.long().to(device),rj.long().to(device)
    def _lp(self,m,src,tgt,vec):
        logits=m(src,tgt[:,:-1],vec); labels=tgt[:,1:]; lp=F.log_softmax(logits,-1).gather(2,labels.unsqueeze(-1)).squeeze(-1); mask=labels!=self.tokenizer.PAD_ID; s=(lp*mask).sum(-1); return s/mask.sum(-1).clamp(min=1) if self.cfg.length_normalization else s
    def _dpo_loss(self,pc,pr,rc,rr):
        z=float(self.cfg.beta)*((pc-rc)-(pr-rr)); return -F.logsigmoid(z).mean(),z.mean(),(z>0).float().mean()
    def train(self):
        c=self.cfg; device=torch.device(f'cuda:{c.learner_gpu}'); torch.cuda.set_device(device); t=self.tokenizer; mc=_model_cfg(c,t)
        policy=MambaSeq2Seq(mc,t).to(device=device,dtype=c.dtype); ref=MambaSeq2Seq(mc,t).to(device=device,dtype=c.dtype)
        policy.load_state_dict(_state(c.policy_checkpoint_path or c.sft_checkpoint_path,device),strict=False); ref.load_state_dict(_state(c.sft_checkpoint_path,device),strict=False); ref.eval()
        for p in ref.parameters(): p.requires_grad=False
        opt=torch.optim.AdamW(policy.parameters(),lr=float(c.learning_rate),weight_decay=float(c.weight_decay)); torch.save(policy.state_dict(),self.sync_path)
        q=mp.Queue(maxsize=c.data_queue_max_size); counter=mp.Value('i',0); stop=mp.Event(); procs=[mp.Process(target=actor_worker,args=(i,g,c,q,counter,stop,self.sync_path)) for i,g in enumerate(c.actor_gpus)]
        for p in procs:p.start()
        buf=[]; step=0
        try:
            while step<int(c.max_steps):
                try: buf.append(q.get(timeout=5))
                except queue.Empty: continue
                if len(buf)<int(c.batch_size): continue
                src,vec,ch,rj=self._collate(buf[:int(c.batch_size)],device); del buf[:int(c.batch_size)]
                pc=self._lp(policy,src,ch,vec); pr=self._lp(policy,src,rj,vec)
                with torch.no_grad(): rc=self._lp(ref,src,ch,vec); rr=self._lp(ref,src,rj,vec)
                loss,_,_=self._dpo_loss(pc,pr,rc,rr); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(),c.gradient_clip); opt.step(); step+=1
                if step%c.sync_weight_steps==0:
                    tmp=self.sync_path+'.tmp'; torch.save(policy.state_dict(),tmp); os.replace(tmp,self.sync_path)
                    with counter.get_lock(): counter.value+=1
                if step%c.save_steps==0: torch.save({'model_state':policy.state_dict(),'step':step},Path(c.output_dir)/f'dpo_checkpoint_{step}.pt')
        finally:
            stop.set(); [p.join(timeout=5) for p in procs]
