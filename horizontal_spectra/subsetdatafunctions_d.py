import os
import numpy as np
from datetime import datetime


def sortfilenames(filelist):
    datep=[fi.split("_")[-1][:-4] for fi in filelist]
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

def listfiles(directory,varname):
    lis=os.listdir(directory)
    #Expecting file name in the form DYAMONDwinter2_atm_selmls_10min_'+varname_filename(varname)+'_ML_20200129T240000Z.nc'
    filebeg='DYAMONDwinter2_atm_selmls_10min_'+varname_filename(varname)+'_ML_'
    onevarfiles=[b for b in lis if b.startswith(filebeg)]
    sf=sortfilenames(onevarfiles)
    return sf

def varname_filename(varname):
    if varname=="pres":
        r="p"
    elif varname=="temp":
        r="T"    
    else:
        r=varname
    return r

def fillnovalues(tri_list):
    #Input is list of big triangle, each containing a list of indices to small triangles inside this big triangle
    #Output is a 2d array, s.t. tl2[i] is the list of triangles inside triangle i, supplemented by value -1 where no values are present
    #The second output is the array with maximal indices.
    shapes=[len(tr) for tr in tri_list]
    tl2=np.full((len(tri_list),np.amax(shapes)),-1)
    for ti in range(len(tri_list)): tl2[ti,0:shapes[ti]]=tri_list[ti]
    return np.array(tl2),np.array(shapes)


def subset_triangle_trilist_xy(grid_high,icondata,trilist,trilen,tri_i):
    subtri=trilist[tri_i][0:trilen[tri_i]]
    return icondata.var[...,subtri],grid_high.coord_x[subtri],grid_high.coord_y[subtri]
