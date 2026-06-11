import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.figure import figaspect
import spectra3D_GWs.decomposition as dec
import gc
from spectra3D_GWs.plot_global_map_final import read_decomposition,select_triangle
import paths_general as pg

def read_averages_uv(directory,fn_beg,fn_end):
    varlist=["u","v"] 
    paths=[directory+fn_beg+v+fn_end for v in varlist]
    vars= [xr.open_dataset(path)['var'].data for path in paths]
    names=["u","v"]
    di=dict(zip(names,vars))
    return di 

def plotplusdecomp_u2(datadir,filename_plus,av_dir,av_filename_beg,av_filename_end,path_grid,plotdir):
    tri_i=125 #Index of triangle, for paper 105 or 125
    zi=0
    ti=0#Time step
    varname_plus="E_plus"
    ampls_plus,k,l,omega,maxind,ntri,alt=read_decomposition(datadir,filename_plus)
    amplssub_plus,k,l=select_triangle(ampls_plus,k,l,maxind,tri_i,zi)
    del ampls_plus
    print("Spectrum read")
    
    lat=xr.open_dataset(path_grid).clat.data[ntri[tri_i]]
    f=dec.coriolis_parameter(lat)
    del lat
    gc.collect()

    data_av=read_averages_uv(av_dir,av_filename_beg,av_filename_end)
    print("Av read")
    wilen=len(omega)
    data_av=dec.average_averages_length(data_av,wilen)
    print("averaged")
    data_av=dec.select_one_averaged(data_av,ti,zi,ntri[tri_i])
    print("selected")

    #Compute omega hat
    freqs={'k':k,'l':l,'omega':omega}
    omega_hat=dec.intrinsic_frequency(freqs,data_av['u'],data_av['v'])
    Ek_plus=np.abs(amplssub_plus)**2
    del amplssub_plus
    fract=np.nansum(Ek_plus[omega_hat>f])/np.nansum(Ek_plus[omega_hat<-f])
    print("Fraction between downward and upward propagating waves is "+str(fract))
    fract=np.nansum(Ek_plus[omega_hat<-f])/np.nansum(Ek_plus)
    print("Percentage of the upward propagating waves is "+str(fract))
    il0=np.where(freqs['l']==0)[0][0]
    tf_plus=np.log10(Ek_plus[:,il0,:])
    del Ek_plus
    gc.collect()
    k2d,o2d=np.meshgrid(k,omega)
    
    u=data_av['u']
    v=data_av['v']
    omh=np.zeros_like(tf_plus,dtype=bool)
    omh[o2d-k2d*u-l[il0]*v>f]=1
    omh[o2d-k2d*u-l[il0]*v<-f]=1

    ncol=1
    nrow=1
    dx=1; dy=1
    w,h = figaspect(float(dy * nrow) / float(dx * (ncol+1)))
    fig, axs = plt.subplots(nrow,ncol, sharex=True, sharey=True, layout="constrained")

    amax=np.nanmax(np.ma.masked_invalid(tf_plus[omh]))
    amin=np.nanmin(np.ma.masked_invalid(tf_plus[omh]))

    #im=plt.pcolormesh(k*1000,omega,np.ma.masked_invalid(tf_plus)) #General
    #im=plt.pcolormesh(k*1000,omega,np.ma.masked_invalid(tf_plus), vmin=-6, vmax=2) #Scaling for triangle 105
    im=plt.pcolormesh(k*1000,omega,np.ma.masked_invalid(tf_plus), vmin=-5, vmax=3) #Scaling for triangle 4733
    
    miny,maxy=np.nanmin(omega),np.nanmax(omega)

    kmin,kmax=np.amin(k2d[omh]),np.amax(k2d[omh])
    omin,omax=np.abs(f)+l[il0]*v+kmin*u,np.abs(f)+l[il0]*v+kmax*u
    ks=[kmin*1000,kmax*1000]
    os=[omin,omax]
    axs.plot(ks,os,'black')

    #Second line
    omin,omax=-np.abs(f)+l[il0]*v+kmin*u,-np.abs(f)+l[il0]*v+kmax*u
    os=[omin,omax]
    axs.plot(ks,os,'black')

    plt.axhline(0,color='gray')

    axs.set_xlim([kmin*1000, kmax*1000])
    axs.set_ylim([miny, maxy])

    cbar=fig.colorbar(im)
    axs.set_xlabel(r"$k$ [rad km$^{-1}$]",size=15) #lambda_x=2 pi/k
    axs.set_ylabel(r"$\omega$ [rad s$^{-1}$]",size=15)
    cbar.set_label(label=r"log($|\hat{u}|^2$)",size=15)
    cbar.ax.tick_params(labelsize=15)
    plt.xticks(size=15)
    plt.yticks(size=15)
    plt.savefig(plotdir+"omega-u2-spectrum-msel-"+varname_plus+"-t4733-up.pdf", bbox_inches='tight')
    plt.close()


def plotoriginal_origshape(datadir,filename_plus,path_grid,plotdir):
    tri_i=125 #Index of triangle (105 or 125 for the paper)
    zi=0
    varname_plus="u"
    ampls_plus,k,l,omega,maxind,ntri,alt=read_decomposition(datadir,filename_plus,True)
    amplssub_plus,k,l=select_triangle(ampls_plus,k,l,maxind,tri_i,zi)
    del ampls_plus
    print("Spectrum read")
    
    lat=xr.open_dataset(path_grid).clat.data[ntri[tri_i]]
    f=dec.coriolis_parameter(lat)
    del lat
    gc.collect()

    #Compute omega hat
    freqs={'k':k,'l':l,'omega':omega}
    sizev=np.abs(amplssub_plus)
    del amplssub_plus
    il0=np.where(freqs['l']==0)[0][0]
    tf_plus=np.log10(sizev[:,il0,:]**2)
    del sizev
    gc.collect()
    k2d,o2d=np.meshgrid(k,omega)

    ncol=1
    nrow=1
    dx=1; dy=1
    w,h = figaspect(float(dy * nrow) / float(dx * (ncol+1)))
    fig, axs = plt.subplots(nrow,ncol, sharex=True, sharey=True, layout="constrained")

    
    im=plt.pcolormesh(k*1000,omega,np.ma.masked_invalid(tf_plus), vmin=-5, vmax=3) #Scaling for triangle 4733
    #im=plt.pcolormesh(k*1000,omega,np.ma.masked_invalid(tf_plus), vmin=-6, vmax=2) #Scaling for triangle 105
    
    miny,maxy=np.nanmin(omega),np.nanmax(omega)

    kmin,kmax=np.amin(k2d),np.amax(k2d)

    plt.axhline(0,color='gray')

    axs.set_xlim([kmin*1000, kmax*1000])
    axs.set_ylim([miny, maxy])

    cbar=fig.colorbar(im)
    axs.set_xlabel(r"$k$ [rad km$^{-1}$]",size=15) #lambda_x=2 pi/k
    axs.set_ylabel(r"$\omega$ [rad s$^{-1}$]",size=15)
    cbar.set_label(label=r"log($|\hat{u}|^2}$)",size=15)
    cbar.ax.tick_params(labelsize=15)
    plt.xticks(size=15)
    plt.yticks(size=15)
    plt.savefig(plotdir+"omega-spectrum-original-"+varname_plus+"-t4733.pdf", bbox_inches='tight')
    plt.close()


if __name__ == "__main__":

    plotdir=pg.plot_dir+"sp3d/"
    path_grid=pg.fn_grid_low

    av_dir=pg.av_dir
    av_filename_beg="average_"
    av_filename_end="-sphere.nc"

    #First, plot a cross-section of the 3D spectrum of gravity waves
    datadir=pg.gwsp_dir
    filename="decomposed_u_gw_minus_group-36.nc"
    filename1="decomposed_u_gw_plus_group-36.nc" #Group 36 for the triangle 4733, group 0 for triangle 105 (triangles in the paper)
    
    plotplusdecomp_u2(datadir,filename1,av_dir,av_filename_beg,av_filename_end,path_grid,plotdir)

    #Second, plot a cross-section of the 3D spectrum before the projection
    datadir=pg.timesp_dir+"u/"
    filename="sp3D-u-ny4_window_group-36.nc"
    
    plotoriginal_origshape(datadir,filename,path_grid,plotdir)
