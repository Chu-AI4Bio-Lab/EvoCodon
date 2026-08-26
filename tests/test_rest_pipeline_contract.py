from evocodon.rest import ReSTConfig, ReSTHarmonizer

class Identity:
    def propose(self, *, source_cds, **kwargs):
        return [source_cds]

def test_rest_interface():
    harmonizer = ReSTHarmonizer(Identity(), ReSTConfig(window_size=5, overlap_tolerance=15.0))
    result = harmonizer.harmonize('ATG' + 'GCT' * 20 + 'TAA', 'Homo sapiens', 'Escherichia coli')
    assert result.candidates
    assert result.metadata['pipeline'] == 'evocodon.rest.interface.v2'
