from dataclasses import dataclass,asdict,field
@dataclass(frozen=True)
class ReSTCandidate:
    rank:int; cds:str; protein:str; profile_similarity:float; profile_overlap:float; mse:float; pcc:float; dtw:float; naturalness:float|None=None; origin:str='optimizer'
@dataclass(frozen=True)
class ReSTResult:
    source_cds:str; protein:str; source_species:str; target_species:str; candidates:list[ReSTCandidate]; metadata:dict=field(default_factory=dict)
    def to_dict(self): return asdict(self)
