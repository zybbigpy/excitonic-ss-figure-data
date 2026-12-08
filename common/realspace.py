"""Exact evaluation of the finite Fourier series of the HFB real-space fields.

The coefficient file holds, for the 37 reciprocal vectors G of the HFB basis, the Fourier coefficients of the
carrier densities (density_coefficients, 4 channels: n_e, projected electron vacancy, n_h, projected hole
vacancy) and of the two spinor components of the interlayer pair field (pair_coefficients). Fields are
evaluated on a square grid in units of the crystal constant a_c, with the crystal centre at `center`.
"""
import numpy as np


def evaluate(data, grid):
    """Separable evaluation using only the distinct Cartesian components of G."""
    R=data['reciprocal_indices']
    G=R@data['bvec']
    sx=R[:,0]+R[:,1];sy=R[:,1]-R[:,0]
    ux,ix=np.unique(sx,return_inverse=True)
    uy,iy=np.unique(sy,return_inverse=True)
    kx=np.array([G[np.flatnonzero(sx==v)[0],0] for v in ux])
    ky=np.array([G[np.flatnonzero(sy==v)[0],1] for v in uy])
    assert np.max(abs(G[:,0]-kx[ix]))<1e-12
    assert np.max(abs(G[:,1]-ky[iy]))<1e-12
    Ex=np.exp(1j*np.outer(grid*data['ac'],kx))
    Ey=np.exp(1j*np.outer(grid*data['ac'],ky))
    shift=np.exp(1j*(G@data['center']))
    coeff=np.concatenate([data['density_coefficients'],data['pair_coefficients']])
    fields=[]
    for channel in coeff:
        matrix=np.zeros((len(uy),len(ux)),complex)
        matrix[iy,ix]=channel*shift
        fields.append((Ey@matrix)@Ex.T)
    densities=np.stack([v.real for v in fields[:4]])
    qfactor=np.exp(1j*((grid[:,None]*data['Q'][1]+grid[None,:]*data['Q'][0])
                      *data['ac']+data['center']@data['Q']))
    pair=np.stack(fields[4:],axis=-1)*qfactor[...,None]
    return densities,pair
