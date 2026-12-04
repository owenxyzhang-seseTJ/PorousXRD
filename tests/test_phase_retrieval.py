import numpy as np
import pytest
from porousxrd.phase_retrieval import charge_flip, density_peaks


def sparse_fixture(shape=(9,9,9)):
    density=np.zeros(shape)
    density[1,2,3]=6.
    density[5,6,2]=4.
    density[3,1,7]=2.
    frequencies=[np.rint(np.fft.fftfreq(n)*n).astype(int) for n in shape]
    hkl=np.stack(np.meshgrid(*frequencies,indexing='ij'),axis=-1).reshape(-1,3)
    amplitudes=np.abs(np.fft.fftn(density)).reshape(-1)
    return density,hkl,amplitudes


def test_charge_flipping_recovers_sparse_density_from_moduli():
    density,hkl,amplitudes=sparse_fixture()
    result=charge_flip(hkl,amplitudes,grid_shape=density.shape,n_iterations=300,
                       n_starts=2,seed=7,delta_sigma=0.5,cleanup_cycles=100)[0]
    assert result.amplitude_residual < 1e-7
    # A density solution remains ambiguous under origin shifts and inversion.
    correlations=[]
    for candidate in [result.density,result.density[tuple(np.ix_(*[(-np.arange(n))%n for n in density.shape]))]]:
        corr=np.fft.ifftn(np.fft.fftn(density)*np.conj(np.fft.fftn(candidate))).real
        correlations.append(np.max(corr)/np.sqrt(np.sum(density**2)*np.sum(candidate**2)))
    assert max(correlations)>0.999999
    peaks=density_peaks(result.density,number=3,minimum_separation_voxels=1)
    assert len(peaks)==3
    assert result.metadata['residual_before_amplitude_projection']
    assert not result.metadata['unique_structure_proven']


def test_inconsistent_friedel_data_rejected():
    with pytest.raises(ValueError,match='Friedel'):
        charge_flip([[1,0,0],[-1,0,0],[0,1,0]],[1.,2.,3.],n_iterations=1)


def test_aliasing_and_even_grid_rejected():
    with pytest.raises(ValueError,match='odd'):
        charge_flip([[1,0,0],[0,1,0],[0,0,1]],[1.,2.,3.],grid_shape=(8,9,9),n_iterations=1)
    with pytest.raises(ValueError,match='unaliased'):
        charge_flip([[8,0,0],[0,1,0],[0,0,1]],[1.,2.,3.],grid_shape=(9,9,9),n_iterations=1)
