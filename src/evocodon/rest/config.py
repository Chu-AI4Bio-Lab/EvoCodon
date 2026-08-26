from dataclasses import dataclass,asdict
@dataclass(frozen=True)
class ReSTConfig:
    window_size:int
    overlap_tolerance:float
    def __post_init__(self):
        if self.window_size<=0: raise ValueError('window_size must be positive')
        if self.overlap_tolerance<0: raise ValueError('overlap_tolerance cannot be negative')
    def to_dict(self): return asdict(self)
