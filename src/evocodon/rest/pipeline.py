"""ReST biological objective and pluggable optimizer contract."""
from typing import Protocol,Callable
from evocodon.data.sequence import normalize_cds,translate_cds
from evocodon.rest.cfu import CFURepository
from evocodon.rest.profiles import centered_minmax_profile,compare_profiles
from evocodon.rest.result import ReSTCandidate,ReSTResult
class ReSTOptimizer(Protocol):
    def propose(self,*,source_cds,protein,source_species,target_species,target_profile,source_cfu,target_cfu)->list[str]: ...
class ReSTHarmonizer:
    def __init__(self,optimizer,config,cfu_table_path=None,naturalness_scorer:Callable|None=None): self.optimizer=optimizer; self.config=config; self.cfu=CFURepository(cfu_table_path) if cfu_table_path else CFURepository(); self.naturalness_scorer=naturalness_scorer
    def harmonize(self,source_cds,source_species,target_species):
        source_cds=normalize_cds(source_cds); protein,_=translate_cds(source_cds,add_terminal_stop=False); source=self.cfu.query(source_species); target=self.cfu.query(target_species)
        target_profile=centered_minmax_profile(source_cds,source.frequencies,self.config.window_size)
        proposed=self.optimizer.propose(source_cds=source_cds,protein=protein,source_species=source.matched_name,target_species=target.matched_name,target_profile=list(target_profile),source_cfu=dict(source.frequencies),target_cfu=dict(target.frequencies))
        out=[]; seen=set()
        for cds in proposed or []:
            cds=normalize_cds(cds)
            if cds in seen: continue
            seen.add(cds); translated,_=translate_cds(cds,add_terminal_stop=False)
            if translated!=protein: continue
            profile=centered_minmax_profile(cds,target.frequencies,self.config.window_size)
            if len(profile)!=len(target_profile): continue
            m=compare_profiles(target_profile,profile,overlap_tolerance=self.config.overlap_tolerance); n=None if self.naturalness_scorer is None else float(self.naturalness_scorer(protein,cds,target.matched_name))
            out.append(ReSTCandidate(len(out)+1,cds,translated,m.similarity,m.overlap,m.mse,m.pcc,m.dtw,n))
        return ReSTResult(source_cds,protein,source.matched_name,target.matched_name,out,{'pipeline':'evocodon.rest.interface.v2','profile_config':self.config.to_dict()})
