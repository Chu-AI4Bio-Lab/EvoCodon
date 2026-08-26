from pathlib import Path
from evocodon.model.config import ModelConfig
ROOT=Path(__file__).parents[1]
def test_reference_defaults_are_compact():
    c=ModelConfig(); assert c.d_model<=256 and c.n_encoder_layers<=3 and c.n_decoder_layers<=3 and c.max_position_embeddings<=1024
def test_policy_specific_modules_absent():
    assert not (ROOT/'src/evocodon/dpo/scorer.py').exists(); assert not (ROOT/'src/evocodon/dpo/minmax.py').exists(); assert not (ROOT/'src/evocodon/rest/stopping.py').exists(); assert not (ROOT/'docs/release_scope.md').exists()
def test_dpo_provider_driven():
    s=(ROOT/'src/evocodon/dpo/trainer.py').read_text(); assert 'PreferenceProvider' in s and 'score_candidates' not in s and 'passes_hard_filters' not in s
def test_rest_has_no_training_loop():
    s=(ROOT/'src/evocodon/rest/pipeline.py').read_text(); assert 'optimizer.step' not in s and 'torch.optim' not in s
