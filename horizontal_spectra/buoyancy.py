import numpy as np
import numba as nb
from gc import collect

@nb.jit(nopython=True)
def temp_to_potential_temp(pres,temp):
    p0=100000 #1000 hPa
    Rcp=0.286 #R/c_p
    temp[:]=temp*(p0/pres)**Rcp

@nb.jit(nopython=True)
def pottemp_to_b(T,thetabar,triinds):
    g=9.81
    T[:,:,triinds]=-g*(T[:,:,triinds]-thetabar)/thetabar


def compute_buoyancy(p,T,trilist,trilen):
    #Compute the buoyancy from pressure and temperature by -g theta'/theta_bar, where theta_bar is average over triangle
    temp_to_potential_temp(p,T)
    #Loop through the triangles, compute thetabar and theta', evaluate buoyancy as the difference
    for i in range(0,len(trilen)):
        triinds=trilist[i][0:trilen[i]]
        #Loop over heights and times: #To be substituted by average across a dimension
        thetabar=np.mean(T[:,:,triinds],axis=2)[...,None]
        pottemp_to_b(T,thetabar,triinds)
    return T