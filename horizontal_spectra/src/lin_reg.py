import numpy as np
import scipy.linalg as la
import time

#This is a modified version of the code available as
#Chew, R. (2026). pyCSA (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.20634759

def get_coeffs(fobj):
    Ncos = fobj.bf_cos
    Nsin = fobj.bf_sin

    coeff = np.hstack([Ncos,Nsin])

    if fobj.grad: coeff = np.vstack([coeff,coeff])

    return coeff


def do_inversion(fobj, cell, lmbda = 0.0):

    coeff = get_coeffs(fobj)

    E_tilda_lm = np.dot(coeff.T, coeff)

    trace = np.trace(E_tilda_lm) / len(np.diag(E_tilda_lm)) * lmbda
    szc = E_tilda_lm.shape[0]
    for ttr in range(szc):
        E_tilda_lm[ttr,ttr] += trace 

    E_tilda_lm_inv=la.inv(E_tilda_lm)
    fobj.E_tilda_lm_inv=E_tilda_lm_inv
    fobj.coeff=coeff

def do_solve(fobj, cell,reconstruct=True): 
    st1=time.time()  
    E_tilda_lm_inv=fobj.E_tilda_lm_inv
    coeff=fobj.coeff
    if fobj.grad:
        cell.get_grad()
        data = cell.grad_topo_m
    else:
        data = cell.topo_m
    h_tilda_l = np.dot(coeff.T, data.reshape(-1,1)).flatten()
    a_m=E_tilda_lm_inv.dot(h_tilda_l)
    cc1=time.time()
    #print("solving another level/time took "+ str(cc1-st1)+" s")
    if reconstruct:
        data_recons = coeff.dot(a_m)
        return a_m, data_recons
    else:
        return a_m,cc1-st1