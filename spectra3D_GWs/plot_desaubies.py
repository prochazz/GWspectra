
import numpy as np
import xarray as xr
from spectra3D_GWs.energy_from_u import Etot_from_u_lev
from spectra3D_GWs.decomposition import read_averages,average_averages_length,intrinsic_frequency,coriolis_parameter,vertical_wavenumber_gw_full
from spectra3D_GWs.plot_global_map_final import read_decomposition,select_triangle
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import math
import itertools
import paths_general as pg

def azimuthal_angle(k,l):
    k2,l2=np.meshgrid(k,l)
    theta=np.arctan2(l2,k2)
    return theta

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

def mask_directions_4(phi):
    m1=np.logical_and(phi>-45,phi<=45)
    m2=np.logical_and(phi>45,phi<=135)
    m3=np.logical_or(phi>135,phi<=-135)
    m4=np.logical_and(phi>-135,phi<=-45)
    return [m1,m2,m3,m4]

def desaubies_mm(mmstar,s,t):
    return (mmstar**s)/(1-(mmstar**(s+t)))
def desaubies_omega(omegahat,r):
    return (omegahat**(-r))




def plot_1d_spectrum_omega_gridded(plotdir, om, mm, s, r, t, Eplus, mi,plus, cmap='viridis',tolabel=""):
    #Prepare target plot
    Edes=desaubies_omega(om,r)
    #Rescale to fit maximum of Eplus
    C=np.nanmax(Eplus)/np.nanmax(Edes)*3 #three times to be above the lines
    Edes=Edes*C

    # build segments: each line is (N,2) array of (x,y) points
    segments = [np.column_stack((om, Eplus[:, i])) for i in range(len(mm))]
    # scalars to map to colors: use mm (or an index/other array)
    c = np.array(mm)  # shape (n_lines,)
    # create LineCollection; array=c maps each segment to a color
    lc = LineCollection(segments, array=c, cmap=plt.get_cmap(cmap), linewidths=1.5)
    fig, ax = plt.subplots()
    ax.add_collection(lc)
    plt.plot(om,Edes,linestyle="dashed",color="k")
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(np.min(om), np.max(om))
    ax.autoscale_view()                 # autoscale y-limits to data
    cbar = fig.colorbar(lc, ax=ax)
    if plus:
        cbar.set_label(r"$m \backslash m_{*}$", fontsize=15)
    else:
        cbar.set_label(r"$-m \backslash m_{*}$", fontsize=15)
    cbar.ax.tick_params(labelsize=15)
    ax.set_xlabel(r"$\hat{\omega}$ [rad s$^{-1}$]", fontsize=15)
    ax.set_ylabel(r"$E_{gw}$ [kg m$^{-1}$ s$^{-2}$]", fontsize=15)
    ax.tick_params(axis='both', which='both', labelsize=15)
    if plus:
        fig.savefig(plotdir + "spectrum_1d_omega_gridded_" + str(mi) + tolabel+".png", bbox_inches='tight')
    else:
        fig.savefig(plotdir + "spectrum_1d_omega_gridded_" + str(mi) + "-minus"+tolabel+".png", bbox_inches='tight')
    plt.close(fig)

def plot_1d_spectrum_m_gridded(plotdir, om, mm, s, r, t, Eplus, mi,plus, cmap='viridis',tolabel=""):
    #Prepare target plot
    Edes=desaubies_mm(mm,s,t)
    #Rescale to fit maximum of Eplus
    C=np.nanmax(Eplus)/np.nanmax(Edes)*3
    Edes=Edes*C

    # each line corresponds to a fixed om[i] plotted vs mm
    segments = [np.column_stack((mm, Eplus[i, :])) for i in range(len(om))]
    # choose scalars to map to colors (use om values)
    c = np.array(om)
    lc = LineCollection(segments, array=c, cmap=plt.get_cmap(cmap), linewidths=1.5)
    fig, ax = plt.subplots()
    ax.add_collection(lc)
    plt.plot(mm,Edes,linestyle="dashed",color="k")
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(np.min(mm), np.max(mm))
    ax.autoscale_view()           # adjust y-limits to data
    cbar = fig.colorbar(lc, ax=ax)
    cbar.set_label(r"$\hat{\omega}$ [rad s$^{-1}$]", fontsize=15)
    if plus:
        ax.set_xlabel(r"$m \backslash m_{*}$", fontsize=15)
    else:
        ax.set_xlabel(r"$-m \backslash m_{*}$", fontsize=15)
    ax.set_ylabel(r"$E_{gw}$ [kg m$^{-1}$ s$^{-2}$]", fontsize=15)
    cbar.ax.tick_params(labelsize=15)
    ax.tick_params(axis='both', which='both', labelsize=15)
    if plus:
        fig.savefig(plotdir + "spectrum_1d_m_" + str(mi) +tolabel+ ".png", bbox_inches='tight')
    else:
        fig.savefig(plotdir + "spectrum_1d_m_" + str(mi) + "-minus"+tolabel+".png", bbox_inches='tight')
    plt.close(fig)

def grid_momega(m_gw_plus,mstar,omega_hat,Eplus,mask):
    mmout=np.logspace(-2, np.log10(3),31) #Output axis of m/mstar between 10^-2 and 3
    omout=np.logspace(-4,-2,31) #Output axis of omega_hat 30 points between 10^-4 and 10^-2
    mm=m_gw_plus[:,mask].flatten()/mstar
    om=omega_hat[:,mask].flatten()
    Eplus_f=Eplus[:,mask].flatten()
    Eplus_gridded=np.empty((len(omout)-1,len(mmout)-1))
    Eplus_gridded.fill(np.nan)
    #Average 1D array Eplus_f with 1D coordinates of the same length (mm and om) on the grid defined by omout and mmout
    imm=np.digitize(mm,mmout)-1
    iom=np.digitize(om,omout)-1
    for io,im in itertools.product(range(len(omout)-1),range(len(mmout)-1)):
        toaverage=np.logical_and(imm==im,iom==io)
        Eplus_gridded[io,im]=np.nanmean(Eplus_f[toaverage])
    #Remove the empty edges
    mmout_fin=(mmout[:-1]+mmout[1:])/2
    omout_fin=(omout[:-1]+omout[1:])/2
    return Eplus_gridded,omout_fin,mmout_fin


def process_all_triangles_desspec(datadir, av_dir, av_filename_beg, av_filename_end, path_grid, zi, nrgroups, nrtri, mstar):
    fname=filename_decomposed("plus",0,decomposed=True) #First read one file to get shapes
    ampls,k_all,l_all,omega,maxind,ntri,alt=read_decomposition(datadir,fname)
    data_av=read_averages(av_dir,av_filename_beg,av_filename_end)
    wilen=len(omega)
    data_av=average_averages_length(data_av,wilen)
    data_av=avarage_subset_time_alt(data_av,0,zi)

    #Precompute the coriolis parameter
    lat=xr.open_dataset(path_grid)['clat'].data
    f=coriolis_parameter(lat)

    #Prepare lists for results
    Eplus_all=np.full((4,nrgroups*nrtri,30,30),np.nan) #number of directions, number of triangles, omega_hats,ms 
    Eminus_all=np.full((4,nrgroups*nrtri,30,30),np.nan) #number of directions, number of triangles, omega_hats,ms 

    #Loop through files
    for groupid in range(nrgroups):
        print("Working on group ",groupid)
        #Read a file with all spectra in the group
        fname=filename_decomposed("plus",groupid,decomposed=True)
        ampls,k_all,l_all,omega,maxind,ntri,alt=read_decomposition(datadir,fname)
        #Loop through triangles in the file
        for tri_id in range(len(ntri)):
            #TODO: Check if works for group 2 due to ntri
            #Compute the total energy for the triangle
            amplssub,k,l=select_triangle(ampls,k_all,l_all,maxind,tri_id,zi)
            tri_values=ntri[tri_id]
            ##Evaluate the intrinsic frequency
            freqs={'k':k,'l':l,'omega':omega}
            omega_hat=intrinsic_frequency(freqs,data_av['u'][tri_values],data_av['v'][tri_values])
            data_av1=avarage_subset1d_tri(data_av,tri_values)
            Eplus=Etot_from_u_lev(omega_hat,k,l,f[tri_values],data_av1,np.abs(amplssub),"plus")
            Eminus=Eplus[::-1,::-1,::-1]#Energy with negative m

            #Divide data based on the direction
            phi=np.rad2deg(azimuthal_angle(k,l))
            masks=mask_directions_4(phi)
            mi=0
            for mask in masks:
                m2_gw=vertical_wavenumber_gw_full(freqs['k'],freqs['l'],omega_hat,data_av1['cs2'],data_av1["N2"],f[tri_values],data_av1["H"])
                m_gw_plus=np.sqrt(np.array(m2_gw))
                Egrid,omegagr,mmgr=grid_momega(m_gw_plus,mstar,omega_hat,Eplus,mask)
                Eplus_all[mi,nrtri*groupid+tri_id,:,:]=Egrid
                Egrid,omegagr,mmgr=grid_momega(m_gw_plus,mstar,omega_hat,Eminus,mask) #Negative branch taken with -m_gw_minus
                Eminus_all[mi,nrtri*groupid+tri_id,:,:]=Egrid
                mi=mi+1
    return Eplus_all,Eminus_all,omegagr,mmgr

def save_gridded(Eplus_all,Eminus_all,ntri_all,omegagrid,mmgrid,savepath):
    ds = xr.Dataset(
        data_vars={
            "Eplus": (("direction", "ntri", "omega", "mm"), Eplus_all),
            "Eminus": (("direction", "ntri", "omega", "mm"), Eminus_all),
        },
        coords={
            "direction": np.arange(4),
            "ntri": ntri_all,
            "omega": omegagrid,
            "mm": mmgrid,
        },
    )
    ds.to_netcdf(savepath)

def read_gridded(savepath):
    ds=xr.open_dataset(savepath)
    return ds.Eplus.data,ds.Eminus.data,ds.mm.data,ds.omega.data, ds.ntri.data

def average_for_latitudes(E,path_grid,lat1,lat2):
    lat=xr.open_dataset(path_grid)['clat'].data*180/math.pi
    mask=np.logical_and(lat>lat1,lat<=lat2)
    Eres=np.nanmean(E[mask,:,:],axis=0)
    print(Eres.shape)
    return Eres

def average_spectra_latranges(Eplus_all,latranges,path_grid):
    E1=average_for_latitudes(Eplus_all,path_grid,latranges[0],latranges[1])
    E2=average_for_latitudes(Eplus_all,path_grid,latranges[1],latranges[2])
    E3=average_for_latitudes(Eplus_all,path_grid,latranges[2],latranges[3])
    return [E1,E2,E3]

if __name__ == "__main__":
    datadir=pg.gwsp_dir
    filename_beg="decomposed_u_gw_minus_group-" #+str(groupid)+".nc"
    filename1_beg="decomposed_u_gw_plus_group-"
    plotdir=pg.plot_dir+"decomposition/"
    savepath=pg.fileplot_dir+"decomposed-binned.nc"

    av_dir=pg.av_dir
    av_filename_beg="average_"
    av_filename_end="-sphere.nc"

    path_grid=pg.fn_grid_low
    zi=0

    nrgroups=160
    nrtri=128

    #Constants for the Desaubies spectrum
    mstar=2*math.pi/2000 #2 km
    s=1
    t=3
    r=2
    B=1
    
    #Process all triangles:
    #Read averages
    Eplus_all,Eminus_all,omegagrid,mmgrid=process_all_triangles_desspec(datadir, av_dir, av_filename_beg, av_filename_end, path_grid, zi, nrgroups, nrtri, mstar)
    ntri_all=np.arange(nrgroups*nrtri)
    #Saved so that it is not necessary to compute it each time:
    save_gridded(Eplus_all,Eminus_all,ntri_all,omegagrid,mmgrid,savepath) 
    
    Eplus_all,Eminus_all,mmgrid,omegagrid,ntri_all=read_gridded(savepath)
    for i in range(0,4):
        Emean=np.nanmean(Eminus_all[i,...],axis=0)
        #Plot average dependence of energy on intrinsic frequency, compare with Desaubies spectrum:
        plot_1d_spectrum_omega_gridded(plotdir, omegagrid, mmgrid, s, r, t, Emean, i,False) 
        #Plot average dependence of energy on vertical wavenumber, compare with Desaubies spectrum:
        plot_1d_spectrum_m_gridded(plotdir, omegagrid, mmgrid, s, r, t, Emean, i,False) 

    #As in the previous case but divided for individual latitudes
    latranges=[-90,-30,30,90]
    diri=0
    avsp=average_spectra_latranges(Eplus_all[diri,...],latranges,path_grid)
    
    for lati in range(0,3):
        plot_1d_spectrum_omega_gridded(plotdir, omegagrid, mmgrid, s, r, t, avsp[lati], diri,True,tolabel="-lati"+str(lati))
        plot_1d_spectrum_m_gridded(plotdir, omegagrid, mmgrid, s, r, t, avsp[lati], diri,True,tolabel="-lati"+str(lati))

