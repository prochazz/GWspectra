import numpy as np
from spectra3D_GWs import constants

def Etot_from_u_lev(omega_hat,k,l,f,averages,size_u,sign="plus"):
    #Not testing if the points have m^2>0, should be filtered elsewhere...
    #For data of the shape (ntri,nomega,nl,nk) 
    l3d=l[np.newaxis,:,np.newaxis]
    k3d=k[np.newaxis,np.newaxis,:]
    o2=omega_hat**2
    f2=np.array(f**2)
    rhosh=np.transpose(averages['rho'])
    N2sh=np.transpose(averages['N2'])
    cs2sh=np.transpose(averages['cs2'])
    Hsh=np.transpose(averages['H'])
    res=Etot_from_vars_sh(omega_hat, size_u, k3d, l3d, o2, f2, rhosh, N2sh, cs2sh, Hsh,sign) #Safer for catching bugs
    return res

def Etot_from_vars_sh(omega_hat, size_u, k, l, o2, f2, rhosh, N2sh, cs2sh, Hsh,sign):
    m=m_gw(omega_hat,k,l,N2sh,f2,Hsh,sign,cs2sh)
    H_theta=constants.cp/constants.R*Hsh
    v=v_from_u(omega_hat,k,l,np.sqrt(f2),size_u)
    w=w_from_u(omega_hat,k,l,m,np.sqrt(f2),N2sh,Hsh,H_theta,cs2sh,size_u)
    b=b_from_u(omega_hat,k,l,m,np.sqrt(f2),N2sh,Hsh,H_theta,cs2sh,size_u)
    E=np.real((size_u**2+v*v.conjugate()+w*w.conjugate()+b*b.conjugate()/N2sh)*rhosh/4)
    return E


def m_gw(omega_hat,k,l,N2,f2,H,sign,cs2sh):
    #Compute vertical wavenumber from dispersion relation for gravity waves
    #Returns the root of m^2 with the given sign
    kh2=k**2+l**2
    mult=sign2mult(sign)
    with np.errstate(invalid='ignore'):
        if type(cs2sh) is np.ndarray:
            return mult*np.sqrt(kh2*(omega_hat**2-N2)/(f2-omega_hat**2)-1/(4*H**2))
        else:
            return mult*np.sqrt(kh2*(omega_hat**2-N2)/(f2-omega_hat**2)-1/(4*H**2)+omega_hat**2/cs2sh)

def sign2mult(sign):
    if sign=='minus':
        mult=-1
    else:
        mult=1
    return mult

def v_from_u(omega_hat,k3d,l3d,f,u):
    with np.errstate(invalid='ignore'):
        v=(l3d*omega_hat-1j*k3d*f)/(k3d*omega_hat+1j*l3d*f)*u
    return v


def b_from_u(omega_hat,k3d,l3d,m,f,N2,H,H_theta,cs2,u):
    #Eq. 10.108 from Atmospheric dynamics
    den=N2*(omega_hat**2-f**2-cs2*(k3d**2+l3d**2))
    nom=cs2*(k3d*omega_hat+1j*l3d*f)*(1/H_theta-1/2/H+1j*m)
    with np.errstate(invalid='ignore'):
        res=den/nom*u
    return res

def w_from_u(omega_hat,k,l,m,f,N2,H,H_theta,cs2,u):
    b=b_from_u(omega_hat,k,l,m,f,N2,H,H_theta,cs2,u)
    return 1j*omega_hat/N2*b  