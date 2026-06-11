import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from spectra3D_GWs.plot_global_map_final import select_triangle, read_decomposition
from spectra3D_GWs.decomposition import average_averages_length,coriolis_parameter, intrinsic_frequency,read_averages
from spectra3D_GWs.energy_from_u import Etot_from_u_lev
import paths_general as pg

def filename_decomposed(sign,grnr,var="u",decomposed=True):
    if decomposed:
        return "decomposed_"+var+"_gw_"+sign+"_group-"+str(grnr)+".nc"
    else:
        return "sp3D-"+var+"-ny4_window_group-"+str(grnr)+".nc"

def avarage_subset_time_alt(data_av,ti,zi):
    new_dict = {} 
    for key, value in data_av.items():
        new_dict[key]=value[ti,zi,:]
    return new_dict

def avarage_subset1d_tri(data_av,tri):
    new_dict = {} 
    for key, value in data_av.items():
        new_dict[key]=value[tri]
    return new_dict

def read_waveactiondensity_decomposed(datadir,av_dir,path_grid,sign,gr_id,tri_id,zi):
    #Loop over files with group, read the triangles and evaluate the spectrum f (compute Etot) for each triangle
    #Save it to an array of length corresponding to the number of triangles
    print("Starting!")
    #Read first file:
    fname=filename_decomposed(sign,0,decomposed=True)
    ampls,k_all,l_all,omega,maxind,ntri,alt=read_decomposition(datadir,fname)
    #Prepare averages
    data_av=read_averages(av_dir,"average_","-sphere.nc") #For computation of b and m or multiplication by rhobar
    wilen=len(omega)
    data_av=average_averages_length(data_av,wilen)
    data_av=avarage_subset_time_alt(data_av,0,zi)
    #Precompute the coriolis parameter
    lat=xr.open_dataset(path_grid)['clat'].data
    f=coriolis_parameter(lat)
    #Process the spectra
    print("Processing the spectra.")
    fname=filename_decomposed("plus",gr_id,decomposed=True)
    ampls,k_all,l_all,omega,maxind,ntri,alt=read_decomposition(datadir,fname)
    amplssub,k,l=select_triangle(ampls,k_all,l_all,maxind,tri_id,zi)
    fname=filename_decomposed("minus",gr_id,decomposed=True)
    ampls_m,k_all,l_all,omega,maxind,ntri,alt=read_decomposition(datadir,fname)
    amplssub_m,k,l=select_triangle(ampls_m,k_all,l_all,maxind,tri_id,zi)
    tri_values=ntri[tri_id]
    ##Evaluate the intrinsic frequency
    freqs={'k':k,'l':l,'omega':omega}
    omega_hat=intrinsic_frequency(freqs,data_av['u'][tri_values],data_av['v'][tri_values])
    ##Apply the function to the spectrum
    data_av1=avarage_subset1d_tri(data_av,tri_values)
    l3d=l[np.newaxis,:,np.newaxis]*np.ones_like(amplssub,dtype=np.float64)
    k3d=k[np.newaxis,np.newaxis,:]*np.ones_like(amplssub,dtype=np.float64)
    omega_hat[omega_hat<0]=np.nan
    r1=Etot_from_u_lev(omega_hat,k,l,f[tri_values],data_av1,np.abs(amplssub),"plus")/omega_hat
    r2=Etot_from_u_lev(omega_hat,k,l,f[tri_values],data_av1,np.abs(amplssub_m),"minus")/omega_hat
    cp=np.absolute(omega_hat)/np.sqrt(k3d**2+l3d**2)
    return r1,r2,k,l,cp

def binn_3d_variable(var,x,y,z,nz=60):
    var=np.transpose(var,(2,1,0))
    z=np.transpose(z,(2,1,0))
    z[np.logical_not(np.isfinite(z))]=np.nan #Avoid +-inf
    var[np.logical_not(np.isfinite(var))]=0
    #For a variables var with shape (len(x),len(y),len(m)), x with len(x), y with len(y) and z (len(x),len(y),len(m)),
    #the function creates binns of z defined by array z_new between min and max and sums the values inside the bins to an array of shape (len(x),len(y),len(z_new))
    z_new=np.linspace(np.nanmin(z),np.nanmax(z),nz)
    n_bins = len(z_new) - 1
    n_x, n_y, n_m = var.shape
    z_flat = z.reshape(-1, n_m)        # (n_x*n_y, n_m)
    bin_indices = np.digitize(z_flat, z_new) - 1  # 0-based bins
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    var_flat = var.reshape(-1, n_m)    # (n_x*n_y, n_m)
    var_binned = np.zeros((n_x * n_y, n_bins), dtype=var.dtype)
    # Sum var_flat into bins
    for i in range(z_flat.shape[0]): #xyindex
        for m in range(n_m): #z_old index
            b = bin_indices[i, m]
            var_binned[i, b] += var_flat[i, m]
    return var_binned.reshape(n_x, n_y, n_bins).transpose((2,1,0)),z_new

def plotphasespectrum(N_binned,k,l,cp,plotdir,plotname):
    freqs={'k':k,'l':l,'cp':cp}
    sizev=N_binned
    il0=np.where(freqs['l']==0)[0][0]
    tf_plus=np.log10(sizev[:,il0,:])
    del sizev
    k2d,o2d=np.meshgrid(k,cp)

    ncol=1
    nrow=1
    dx=1; dy=1
    fig, axs = plt.subplots(nrow,ncol, sharex=True, sharey=True, layout="constrained")#,figsize=(w,h))
    im=plt.pcolormesh(k*1000,(cp[1:]+cp[:-1])/2,np.ma.masked_invalid(tf_plus))

    
    miny,maxy=np.nanmin(cp),np.nanmax(cp)

    kmin,kmax=np.amin(k2d),np.amax(k2d)

    plt.axhline(0,color='gray')

    axs.set_xlim([kmin*1000, kmax*1000])
    axs.set_ylim([miny, maxy])

    cbar=fig.colorbar(im)
    axs.set_xlabel(r"$k$ [rad km$^{-1}$]",size=15) #lambda_x=2 pi/k
    axs.set_ylabel(r"$|c_{p,h}|$ [m s$^{-1}$]",size=15)
    cbar.set_label(label=r"$log(N)$",size=15)
    cbar.ax.tick_params(labelsize=15)
    plt.xticks(size=15)
    plt.yticks(size=15)
    plt.savefig(plotdir+plotname, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    #Plot phase velocity spectrum for selected subdomains
    print("Started")
    datadir_dec=pg.gwsp_dir
    plotdir=pg.plot_dir+"phasespectrum/"
    av_dir=pg.av_dir
    path_grid=pg.fn_grid_low
    sign="plus"
    gr_id=0#id of the group of the selected triangle # group 0 and tri 105 or group 36 and tri 125 for the cases in the manuscript
    tri_id=105 #Index of triangle in group with gr_id
    zi=0 #Altitude
    N_plus,N_minus,k,l,cp=read_waveactiondensity_decomposed(datadir_dec,av_dir,path_grid,sign,gr_id,tri_id,zi)
    N_binned_plus,cp_out=binn_3d_variable(N_plus,k,l,cp)
    N_binned_minus,cp_out=binn_3d_variable(N_minus,k,l,cp)
    N_binned=N_binned_minus+N_binned_plus
    print("Plotting")
    plotphasespectrum(N_binned,k,l,cp_out,plotdir,      "phasesp-N-total-"+str(gr_id)+"_"+str(tri_id)+".png")
    plotphasespectrum(N_binned_plus,k,l,cp_out,plotdir,  "phasesp-N-plus-"+str(gr_id)+"_"+str(tri_id)+".png")
    plotphasespectrum(N_binned_minus,k,l,cp_out,plotdir,"phasesp-N-minus-"+str(gr_id)+"_"+str(tri_id)+".png")


