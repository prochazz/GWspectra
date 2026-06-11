import numpy as np
import multiprocessing as mp
from functools import partial
import os
import xarray as xr
import paths_general as pg
from math import pi
from spectra3D_GWs.readhorsp import listandread

def compute_omega(time):
    dt0=time[1]-time[0]
    timem=time[1:]-time[:-1]
    assert (timem==dt0).all(), "Data are not equidistant in time"
    dt=dt0.seconds
    fr=-np.fft.fftshift(np.fft.fftfreq(len(time),dt))[::-1]*2*pi #Change the sign and the multiplicators to have the convention of k*x+l*y-omega*t
    return fr

def set_max_size_amplitude(ampls,maxind,tri_i):
    [maxik,maxil]=maxind[tri_i,:]
    amplssub=ampls[:,:,tri_i,:maxil,:maxik]
    return amplssub

def compute_time_spectrum(ampls):
    sp=np.fft.fftshift(np.fft.fft(ampls,axis=0),axes=0)[::-1,...] #::-1 because of the change in omega definition
    return sp

def spectra_on_1_triangle(ampls, maxind, tri_i,shape_or):
    ampls=ampls.reshape(shape_or[:-1])
    ampls=ampls.transpose()
    ampls2=set_max_size_amplitude(ampls,maxind,tri_i)
    spr=compute_time_spectrum(ampls2)
    return spr

def rolling_window(a, window_size):
    shape = (a.shape[0] - window_size + 1, window_size) + a.shape[1:]
    strides = (a.strides[0],) + a.strides
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)

def non_overlapping_windows(a, window_size):
    n = a.shape[0] // window_size  # number of full windows
    trimmed = a[:n * window_size]  # discard leftover elements if any
    return trimmed.reshape(n, window_size, *a.shape[1:])

def compute_time_spectra_window(ampls,time,ntri,k,l,maxind,window_length,rolling):
    #Window length: how many timesteps should be used to calculate the individual spectra. If len(time), uses whole data
    nt_res=len(time)-window_length #Number of timesteps of the resulting spectrum
    resfr=compute_omega(time[0:window_length])#Assumes that the time values are equidistant, so omega will be same for all the data
   
    #Prepare list of windows:
    if rolling:
        lin=rolling_window(ampls,window_length) #Shape of ampls is (time,z,ntri,l,k) => rolling over first dimension
    else:
        lin=non_overlapping_windows(ampls, window_length)
    #Reshape so that the field is 2D with the time axis at the last position (necessary because of the apply_along_axis function)
    lin=np.transpose(lin)
    shape_or=lin.shape
    lin_res = lin.reshape(-1, lin.shape[-1])#Merge all but the last axis
    resspr=[]
    for tri_i in range(0,len(ntri)):
        sp1tr_lambda=lambda am: spectra_on_1_triangle(am, maxind, tri_i,shape_or)
        #spr = sp1tr_lambda(ampls)
        spr=np.apply_along_axis(sp1tr_lambda,0,lin_res)
        sh1=tuple(i for i in range(0, len(spr.shape)))
        newshap=(sh1[-1],)+sh1[:-1]
        sprt=np.transpose(spr,newshap)
        resspr.append(sprt)

    return resspr,resfr #resspr contains list of spectra for individual triangles, resfr is omega with only the time-frequency dimension

def save_time_spectra_window(path,varname,resultspectrum,k,l,maxind,alt,omega,time,tri):
    #Save the horizontal spectra together with the temporal component
    
    ntri=len(tri)
    ntime=resultspectrum[0].shape[0]
    nom=resultspectrum[0].shape[1]
    nz=resultspectrum[0].shape[2]
    fr_big=np.zeros((ntime,nom,nz,ntri,l.shape[1],k.shape[1]),dtype=complex)
    for i in range(0,ntri):
        [maxk,maxl]=maxind[i,:]
        fr_big[:,:,:,i,:maxl,:maxk]=resultspectrum[i]
    resultspectrum=np.transpose(fr_big,(0,2,3,1,4,5))
    save_time_spectra_window_norot(path, varname, resultspectrum, k, l, maxind, alt, omega, time, tri)
    return

def save_time_spectra_window_norot(path, varname, resultspectrum, k, l, maxind, alt, omega, time, tri):
    save_time_spectra_window_norot_realim(path, varname, resultspectrum.real,resultspectrum.imag, k, l, maxind, alt, omega, time, tri)

def save_time_spectra_window_norot_realim(path, varname, resultspectrum_re,resultspectrum_im, k, l, maxind, alt, omega, time, tri):
    #ntime=len(time)-len(omega)+1
    ntime=resultspectrum_re.shape[0]
    ds=xr.Dataset(data_vars=dict(
            ampls_real=(["time","z","ntri","omega","l","k"], resultspectrum_re),
            ampls_imag=(["time","z","ntri","omega","l","k"], resultspectrum_im),
            k=(["ntri", "nk"], k),
            l=(["ntri", "nl"], l),
            omega=(["no"],omega),
            max_ind=(['ntri','dims'],maxind),
        ),
        coords=dict(
            ntri=np.array(tri),
            time=time[:ntime],
            z=alt[:],
        ),
        attrs=dict(description="Fourier amplitudes",
                    varname=varname,),
        )
    ds.to_netcdf(path)


def read_spectrum_write_noav(varname, directory, save_dir, ig):
    rolling=False #Choose if the window of the transform should be rolling
    nrfiles=None #Possibility to limit number of files to be analysed. If None, whole data is taken.
    window_length=24*6#len(time) #Data with 10 minutes intervals, so there is 24*6 values in one day
    save_path=save_dir+"sp3D-"+varname+"-ny4_window_group-"+str(ig)+".nc"
    if os.path.isfile(save_path):
        print("The file from group "+str(ig)+" already exists, continuing with the next one.")
        return
    ampls,time,ntri,k,l,maxind,alt=listandread(directory,varname,ig,nrfiles)
    window_length=24*6#len(time) #Data with 10 minutes intervals, so there is 24*6 values in one day
    #Limit number of timesteps in the resulting files:
    if rolling:
        tm_max=window_length-1+4  #4 timesteps in the resulting code
        ampls=ampls[:tm_max,...]
        time=time[:tm_max]
    resultspectrum,omega=compute_time_spectra_window(ampls,time,ntri,k,l,maxind,window_length,rolling)
    save_time_spectra_window(save_path,varname,resultspectrum,k,l,maxind,alt,omega,time,ntri)
    print("Group "+str(ig)+" finished.")

if __name__ == "__main__":
    varname="p" #To be run for "u","v","w","p","b"
    directory=pg.horsp_dir+varname+"/"
    save_dir=pg.timesp_dir+varname+"/"
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)
        
    processes=5

    proc_group=partial(read_spectrum_write_noav, varname, directory, save_dir)

    #for ig in range(0,160): #For testing purposes
    #    proc_group(ig)
    
    p=mp.Pool(processes)
    p.map(proc_group,np.arange(160))    
    p.close()
    p.join()
