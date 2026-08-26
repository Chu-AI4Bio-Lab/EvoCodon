"""Configurable reference state-space architecture for protein-conditioned CDS modeling.

The module exposes the architectural ideas of EvoCodon without encoding a hosted
model's exact capacity or optimization topology.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba
from mamba_ssm.utils.generation import InferenceParams
try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm
except ImportError:
    class RMSNorm(nn.Module):
        def __init__(self, dim, eps=1e-5):
            super().__init__(); self.eps=eps; self.weight=nn.Parameter(torch.ones(dim))
        def forward(self,x):
            return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps)*self.weight

def flip_padded_sequence(x,lengths):
    b,l,d=x.shape
    p=torch.arange(l,device=x.device).unsqueeze(0).expand(b,-1)
    r=torch.where(p<lengths.unsqueeze(1),lengths.unsqueeze(1)-1-p,p)
    return torch.gather(x,1,r.unsqueeze(-1).expand(-1,-1,d))

class ReferenceBiSSMBlock(nn.Module):
    def __init__(self,d_model,d_state,expand):
        super().__init__(); self.norm=RMSNorm(d_model)
        self.fwd=Mamba(d_model=d_model,d_state=d_state,expand=expand)
        self.bwd=Mamba(d_model=d_model,d_state=d_state,expand=expand)
        self.merge=nn.Linear(2*d_model,d_model)
    def forward(self,x,lengths):
        h=self.norm(x); f=self.fwd(h); b=self.bwd(flip_padded_sequence(h,lengths))
        return self.merge(torch.cat([f,flip_padded_sequence(b,lengths)],-1))

class ReferenceDecoderLayer(nn.Module):
    def __init__(self,d_model,layer_idx,n_heads,d_state,expand,ffn_multiplier):
        super().__init__(); self.self_norm=RMSNorm(d_model)
        self.self_ssm=Mamba(d_model=d_model,d_state=d_state,expand=expand,layer_idx=layer_idx)
        self.cross_norm=RMSNorm(d_model)
        self.cross_attention=nn.MultiheadAttention(d_model,n_heads,batch_first=True)
        self.ffn_norm=RMSNorm(d_model); h=d_model*ffn_multiplier
        self.ffn=nn.Sequential(nn.Linear(d_model,h),nn.GELU(),nn.Linear(h,d_model))
    def forward(self,x,memory,memory_mask=None,inference_params=None):
        x=x+self.self_ssm(self.self_norm(x),inference_params=inference_params)
        q=self.cross_norm(x); a,_=self.cross_attention(q,memory,memory,key_padding_mask=memory_mask,need_weights=False)
        x=x+a; return x+self.ffn(self.ffn_norm(x))
    def allocate_inference_cache(self,*a,**k): return self.self_ssm.allocate_inference_cache(*a,**k)

class ConstraintLayer(nn.Module):
    def __init__(self,tokenizer):
        super().__init__(); self.tokenizer=tokenizer; self.register_buffer('mask_matrix',self._build())
    def _build(self):
        t=self.tokenizer; m=torch.full((t.enc_vocab_size,t.dec_vocab_size),-1e4)
        aa={}
        for c,a in t.genetic_code.items(): aa.setdefault(a,[]).append(c)
        for a,eid in t.enc_tok2id.items():
            ids=[t.dec_tok2id[c] for c in aa.get(a,[]) if c in t.dec_tok2id]
            if ids: m[eid,ids]=0.0
        for i in (t.PAD_ID,t.BOS_ID,t.EOS_ID):
            if i<m.shape[0] and i<m.shape[1]: m[i,i]=0.0
        return m
    def get_mask_for_batch(self,src): return F.embedding(src,self.mask_matrix)

class MambaSeq2Seq(nn.Module):
    """Reference EvoCodon model family implementation."""
    def __init__(self,config,tokenizer):
        super().__init__(); self.config=config; self.tokenizer=tokenizer
        self.enc_embedding=nn.Embedding(config.encoder_vocab_size,config.d_model,padding_idx=tokenizer.PAD_ID)
        self.pos_encoding=nn.Embedding(config.max_position_embeddings,config.d_model)
        self.species_bias=nn.Sequential(nn.Linear(64,config.d_model),nn.Tanh())
        self.species_gate=nn.Sequential(nn.Linear(64,config.d_model),nn.Sigmoid())
        self.encoder_layers=nn.ModuleList([ReferenceBiSSMBlock(config.d_model,config.mamba_d_state,config.mamba_expand) for _ in range(config.n_encoder_layers)])
        self.enc_norm=RMSNorm(config.d_model)
        self.dec_embedding=nn.Embedding(config.decoder_vocab_size,config.d_model,padding_idx=tokenizer.PAD_ID)
        self.decoder_layers=nn.ModuleList([ReferenceDecoderLayer(config.d_model,i,config.n_heads,config.mamba_d_state,config.mamba_expand,config.ffn_multiplier) for i in range(config.n_decoder_layers)])
        self.dec_norm=RMSNorm(config.d_model); self.lm_head=nn.Linear(config.d_model,config.decoder_vocab_size,bias=False)
        self.constraint_layer=ConstraintLayer(tokenizer)
    def encode(self,src_ids,species_vecs):
        n=src_ids.size(1); p=torch.arange(n,device=src_ids.device).unsqueeze(0)
        x=self.enc_embedding(src_ids)+self.pos_encoding(p)
        x=x*(1+self.species_gate(species_vecs).unsqueeze(1))+self.species_bias(species_vecs).unsqueeze(1)
        lengths=(src_ids!=self.tokenizer.PAD_ID).sum(1)
        for layer in self.encoder_layers: x=x+layer(x,lengths)
        return self.enc_norm(x)
    def forward(self,src_ids,tgt_ids,species_vecs,codon_col_indices=None):
        memory=self.encode(src_ids,species_vecs); mask=src_ids==self.tokenizer.PAD_ID
        p=torch.arange(tgt_ids.size(1),device=tgt_ids.device).unsqueeze(0)
        x=self.dec_embedding(tgt_ids)+self.pos_encoding(p)
        for layer in self.decoder_layers: x=layer(x,memory,memory_mask=mask)
        return self.lm_head(self.dec_norm(x))
    @torch.inference_mode()
    def generate(self,src_ids,species_vecs,max_new_tokens=1024,use_constraints=True,temperature=1.0,codon_col_indices=None,constraint_policy='strict_synonymous'):
        if constraint_policy!='strict_synonymous' or not use_constraints:
            raise ValueError('Reference generation exposes strict_synonymous decoding only')
        b=src_ids.size(0); device=src_ids.device; memory=self.encode(src_ids,species_vecs); mm=src_ids==self.tokenizer.PAD_ID
        masks=self.constraint_layer.get_mask_for_batch(src_ids); lengths=(src_ids!=self.tokenizer.PAD_ID).sum(1).clamp(min=1)
        limit=min(max_new_tokens,self.pos_encoding.num_embeddings); ip=InferenceParams(max_seqlen=limit+8,max_batch_size=b)
        ip.key_value_memory_dict={i:l.allocate_inference_cache(b,limit+8,dtype=memory.dtype) for i,l in enumerate(self.decoder_layers)}
        cur=torch.full((b,1),self.tokenizer.BOS_ID,dtype=torch.long,device=device); out=[cur]; done=torch.zeros(b,dtype=torch.bool,device=device)
        bi=torch.arange(b,device=device); eos=torch.full_like(cur,self.tokenizer.EOS_ID)
        for step in range(limit):
            ip.seqlen_offset=step; pos=torch.tensor([[step]],device=device); x=self.dec_embedding(cur)+self.pos_encoding(pos)
            for layer in self.decoder_layers: x=layer(x,memory,memory_mask=mm,inference_params=ip)
            logits=self.lm_head(self.dec_norm(x))[:,-1,:].float(); sp=torch.minimum(torch.full((b,),step+1,device=device,dtype=torch.long),lengths-1)
            logits=logits+masks[bi,sp,:]
            nxt=torch.multinomial(torch.softmax(logits/temperature,-1),1) if temperature>0 else torch.argmax(logits,-1,keepdim=True)
            nxt=torch.where(done.unsqueeze(1),eos,nxt); out.append(nxt); cur=nxt; done|=nxt.squeeze(1)==self.tokenizer.EOS_ID
            if done.all(): break
        return torch.cat(out,1)
