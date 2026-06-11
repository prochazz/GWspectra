import numpy as np
import xarray as xr

def savefunction_4D_diffshapes(kd,ld,freq,tri,varname,time,alt,path):
    #Extend the dimensions to kn_big, ln_big and fr_big, so that it can be written as
    #a 3D variable although the dimensions of idividual triangles slightly differ
    kn_len=np.array([len(kd[i]) for i in range(0,len(kd))])
    ln_len=np.array([len(ld[i]) for i in range(0,len(ld))])
    maxk,maxl=np.amax(kn_len),np.amax(ln_len)
    ntri=len(tri)
    kn_big=np.zeros((ntri,maxk))
    ln_big=np.zeros((ntri,maxl))
    ntim=freq[0].shape[0]
    nz=freq[0].shape[1]
    fr_big=np.zeros((ntim,nz,ntri,maxl,maxk),dtype=complex)
    for i in range(0,ntri):
        kn_big[i,:kn_len[i]]=kd[i]
        ln_big[i,:ln_len[i]]=ld[i]
        fr_big[:,:,i,:ln_len[i],:kn_len[i]]=freq[i]
  
    ds=xr.Dataset(data_vars=dict(
            ampls_real=(["time","z","ntri","l","k"], fr_big.real),
            ampls_imag=(["time","z","ntri","l","k"], fr_big.imag),
            k=(["ntri", "nk"], kn_big),
            l=(["ntri", "nl"], ln_big),
            max_ind=(['ntri','dims'],np.transpose(np.array([kn_len,ln_len]))),
            #center=(['ntri','latlon'],np.transpose(np.array([clat,clon]))),
        ),
        coords=dict(
            ntri=np.array(tri),
            time=time[0:ntim],
            z=alt[0:nz],
        ),

        attrs=dict(description="Fourier amplitudes",
                    varname=varname,),
        )
    ds.to_netcdf(path)