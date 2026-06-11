import xarray as xr
import numpy as np
import os
import math
from datetime import datetime

def readfiles_horsp(listfiles,directory):
    lf2=[directory+lf for lf in listfiles]
    ds=xr.open_mfdataset(lf2,concat_dim="time",combine="nested")
    return ds

def readvars_horsp(listfiles,directory):
    ds=readfiles_horsp(listfiles,directory)
    ampls=ds["ampls_real"]+ds["ampls_imag"]*1j #time,z,ntri,l,k
    time=ds["time"]
    ntri=ds["ntri"]
    k=ds["k"]#ntri,nk
    l=ds["l"]
    #ntri,dims,time or time,ntri,dims -due to the reading procedure the time dimension is added - remove it again
    if ds.max_ind.data.shape[2] == 2:
        maxind=ds["max_ind"][0, ...]
    else:
        maxind = ds["max_ind"][:, :, 0]
    alt=ds["z"]
    return ampls,time,ntri,k,l,maxind,alt #ampls,time,ntri,k,l,maxind,center,alt

def listfiles_horsp(directory,filebeg):
    lis=os.listdir(directory)
    #Expecting file name in the form filebeg+'20200123T000000Z.nc'
    onevarfiles=[b for b in lis if b.startswith(filebeg)]
    sf=sortfilenames(onevarfiles)
    return sf

def sortfilenames(filelist):
    datep=[fi.split("_")[-1][:-4] for fi in filelist]
    #datep=[fi.split("_")[-1][:-15] for fi in filelist]
    dtt=[]
    for datep1 in datep:
        year=datep1[9:11]
        if year=="24":
            day=int(datep1[6:8])
            listdatep1=list(datep1)
            #listdatep1[6:8]=str(day+1)
            listdatep1[9:11]="23"
            listdatep1[11:13]="59"
            datep1=''.join(listdatep1)
        d=datetime.strptime(datep1,"%Y%m%dT%H%M%S")
        dtt.append(d)
    #dtt=[datetime.strptime(datep1,"%Y%m%dT%H%M%S") for datep1 in datep] #e.g.datetime.fromisoformat('20111104T000523') - works in newer version of python only
    order=np.argsort(np.array(dtt))
    sorted=np.array(filelist)[order]
    return sorted.tolist()

def convert_time(time):
    #Convert time from the original format in the files to datetime
    time2=np.empty(len(time),dtype=object)
    for i,t in enumerate(time.values):
        d0=datetime.strptime(str(int(math.floor(t))),"%Y%m%d")
        rest=(t-math.floor(t))
        sec=int(round(24*60*60*rest))
        second=sec % 60
        minute=int(((sec-second)/60) % 60)
        hour=int(math.floor((sec-second)/60/60))
        dt=datetime(d0.year,d0.month,d0.day,hour,minute,second)
        time2[i]=dt
    return time2


def listandread(directory,varname,group,nrfiles=None):
    namebeg="horsp-"+varname+"-ny4_group-"+str(group)+"_"
    l=listfiles_horsp(directory,namebeg)
    if not(nrfiles==None):
        l=l[:nrfiles] 
    #ampls,time,ntri,k,l,maxind,center,alt=readvars_horsp(l,directory)
    ampls,time,ntri,k,l,maxind,alt=readvars_horsp(l,directory)
    time2=convert_time(time)
    #return ampls.values,time2,ntri.values,k.values,l.values,maxind.values,center.values,alt.values
    return ampls.values,time2,ntri.values,k.values,l.values,maxind.values,alt.values
