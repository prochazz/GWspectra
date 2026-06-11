import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from spectra3D_GWs.decomposition import average_averages_length,coriolis_parameter, intrinsic_frequency,vertical_wavenumber_gw,read_averages
from spectra3D_GWs.energy_from_u import Etot_from_u_lev
from   matplotlib.collections import PolyCollection
import cartopy.crs as ccrs
import paths_general as pg

def filename_decomposed(sign,grnr,var="u",decomposed=True):
    if decomposed:
        return "decomposed_"+var+"_gw_"+sign+"_group-"+str(grnr)+".nc"
    else:
        return "sp3D-"+var+"-ny4_window_group-"+str(grnr)+".nc"

def read_decomposition(datadir,filename,orig=False):
    #Read data
    ds=xr.open_dataset(datadir+filename)
    ampls=np.squeeze((ds["ampls_real"]+ds["ampls_imag"]*1j).values) #z,ntri,omega,l,k
    ntri=ds["ntri"].values
    k=ds["k"].values#/1000#ntri,nk #Division only for  the original nonfiltered spectrum.
    l=ds["l"].values#/1000
    if orig:
        l=l/1000
        k=k/1000
    omega=ds['omega'].values
    maxind=ds["max_ind"][:,:].values#ntri,dims
    alt=ds["z"].values
    return ampls,k,l,omega,maxind,ntri,alt

def avarage_subset1d_tri(data_av,tri):
    new_dict = {} 
    for key, value in data_av.items():
        new_dict[key]=value[tri]
    return new_dict

def select_triangle(ampls, k, l, maxind, tri_i, zi):
    [maxik,maxil]=maxind[tri_i,:]
    ksub=k[tri_i,:maxik]
    lsub=l[tri_i,:maxil]
    amplssub=ampls[zi,tri_i,:,:maxil,:maxik]
    return amplssub,ksub,lsub

def avarage_subset_time_alt(data_av,ti,zi):
    new_dict = {} 
    for key, value in data_av.items():
        new_dict[key]=value[ti,zi,:]
    return new_dict

def global_map_energy(path_grid_low,var,figpath,label):
    #Plot the array read in the read_for_global function. Basically the same as the function in test_average.py
    test_averages_noread(path_grid_low,var,figpath,label)
    return

def test_averages_noread(fn_grid_low,var,figpath,label):
    gridfil=xr.open_dataset(fn_grid_low)
    clon_vertices = np.rad2deg(gridfil.clon_vertices.values)#[128:,:]
    clat_vertices = np.rad2deg(gridfil.clat_vertices.values)#[128:,:]

    #-- set contour levels, labels
    ncells, nv = clon_vertices.shape[0], clon_vertices.shape[1]
    varMin=np.nanmin(var)
    varMax=np.nanmax(var)
    print("Minimum ",varMin)
    print("Maximum ",varMax)
    varNum=24+8
    dx=(varMax-varMin)/varNum
    levels=np.linspace(varMin-dx,varMax+dx,varNum+1)
    nlevs  = levels.size
    #-- set projection
    projection = ccrs.PlateCarree()
    #-- create figure and axes instances; we need subplots for plot and colorbar
    fig, ax = plt.subplots(figsize=(10,10), subplot_kw=dict(projection=projection))
    ax.set_global()
    #-- plot land areas at last to get rid of the contour lines at land
    ax.coastlines(linewidth=0.5, zorder=2)
    ax.gridlines(draw_labels=True, linewidth=0.5, color='dimgray', alpha=0.4,
                 zorder=2)
    
    #-- define color map
    cmap     = plt.get_cmap('Reds', nlevs)        #-- read the color map
    cmaplist = [i for i in range(cmap.N)]               #-- color bar indices
    ncol     = len(cmaplist)+1                            #-- number of colors, one additional is the leftmost
    colors   = np.zeros([ncells,4], np.float32)       #-- assign color array for triangles
    #-- set color index of all cells in between levels
    for m in range(0+1,ncol-1):
        vind = []
        for i in range(0,len(var), 1):
            if (var[i] >= levels[m] and var[i] < levels[m+1]):
               colors[i,:] = cmap(cmaplist[m])
               vind.append(i)
        print('set colors: finished level %3d' % m ,
              ' -- %5d ' % len(vind) ,
              ' polygons considered')
        del vind
    #Get white color
    cmap2     = plt.get_cmap('binary', nlevs-1)        #From white (left) to red (right) (in a nasty way)
    
    cmaplist2 = [i for i in range(cmap2.N)] 
    for i in range(0,len(var), 1): #Add values that are lower than minimum
        if var[i]<varMin:
            colors[i,:]=cmap2(cmaplist2[0])
    #-- create the triangles
    clon_vertices = np.where(clon_vertices < -180., clon_vertices + 360., clon_vertices)
    clon_vertices = np.where(clon_vertices >  180., clon_vertices - 360., clon_vertices)

    triangles = np.zeros((ncells, nv, 2), np.float32)

    for i in range(0, ncells, 1):
        triangles[i,:,0] = np.array(clon_vertices[i,:])
        triangles[i,:,1] = np.array(clat_vertices[i,:])

    print('')
    print('--> triangles done')
    #-- create polygon/triangle collection
    coll = PolyCollection(triangles, array=None, fc=colors, edgecolors='none', linewidth=0.05, transform=ccrs.Geodetic(), zorder=0)
    ax.add_collection(coll)

    print('--> polygon collection done')
    #-- add a color bar
    cb = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(vmin=varMin, vmax=varMax))
    cb.set_array([])
    cbar = plt.colorbar(cb,
                        orientation='horizontal',
                        ticks=levels,
                        boundaries=levels,
                        #format='%0.1f', #For u
                        format='%0.2f', #For the fraction
                        shrink=0.8,
                        pad=0.04,
                        aspect=30,
                        )
    plt.setp(cbar.ax.get_xticklabels()[::2], visible=False)
    cbar.ax.tick_params(axis='x', labelrotation=30)
    cbar.set_label(label)
    plt.savefig(figpath,dpi=300, bbox_inches='tight')

def read_total_energy_fraction_upward(datadir,av_dir,path_grid,sign,grmax,zi):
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
    #Prepare output array
    results=np.zeros(len(ntri)*(grmax))
    #Process the spectra
    print("Processing the spectra.")
    for gri in range(0,grmax):
        fname=filename_decomposed(sign,gri,decomposed=True)
        ampls,k_all,l_all,omega,maxind,ntri,alt=read_decomposition(datadir,fname)
        for tri_i in range(0,len(ntri)): #tri_i is index to the triangle ntri[tri_i] in the file ds
            amplssub,k,l=select_triangle(ampls,k_all,l_all,maxind,tri_i,zi)
            tri_values=ntri[tri_i]
            ##Evaluate the intrinsic frequency
            freqs={'k':k,'l':l,'omega':omega}
            omega_hat=intrinsic_frequency(freqs,data_av['u'][tri_values],data_av['v'][tri_values])
            ##Apply the function to the spectrum
            data_av1=avarage_subset1d_tri(data_av,tri_values)
            l3d=l[np.newaxis,:,np.newaxis]*np.ones_like(amplssub,dtype=np.float64)
            k3d=k[np.newaxis,np.newaxis,:]*np.ones_like(amplssub,dtype=np.float64)
            r=Etot_from_u_lev(omega_hat,k,l,f[tri_values],data_av1,np.abs(amplssub),sign)
            splus=np.nansum(r[omega_hat>0])
            sminus=np.nansum(r[omega_hat<0])
            s=sminus/(splus+sminus)
            results[tri_values]=s
            del amplssub,k,l,omega_hat,l3d,k3d,freqs#,mask,mask2
        print("Group "+str(gri)+" processed.")
        del ampls,k_all,l_all,omega,maxind,ntri,alt
    return results


def main_plot_fraction_upward():
    #Define paths to the files, filenames defined by functions
    datadir_dec=pg.gwsp_dir
    plotdir=pg.plot_dir+"decomposition/"
    av_dir=pg.av_dir
    path_grid=pg.fn_grid_low
    save_path=pg.fileplot_dir+"Etot_fraction_upward.nc"
    read=True
    grmax=160 #Maximum number of group to be evaluated, max 160
    sign="plus" #Select the gravity wave mode: minus or plus.
    zi=0 #Index of vertical level

    if read:
        res=xr.open_dataset(save_path)['data'].data
    else:
        res=read_total_energy_fraction_upward(datadir_dec,av_dir,path_grid,sign,grmax,zi)
        save_total(res,save_path)
    figpath=plotdir+"map-Etot-fraction_upward.pdf"
    label=r"$E_{gw}^{up}/E_{gw}$"
    global_map_energy(path_grid,res,figpath,label) 

def save_total(data,path):
    ds=xr.Dataset( data_vars=dict(
        data=(["ntri"], data),),
        attrs=dict(description="Total energy."),
        )
    ds.to_netcdf(path)
 
def zonal_mean_energyplot():
    data_path=pg.fileplot_dir+"Etot-decomposed.nc"
    plotdir=pg.plot_dir+"decomposition/"
    fig_path=plotdir+"zonal_average_decomposed.pdf"
    path_grid=pg.fn_grid_low
    av_path=pg.av_dir+"average_u-sphere.nc"
    ds=xr.open_dataset(data_path)
    du=xr.open_dataset(av_path)
    u=np.average(du["var"].data[:24*6,0,:],axis=0) #shape (20480)
    data=ds.data #shape (20480)
    gridfil=xr.open_dataset(path_grid)
    clat = np.rad2deg(gridfil.clat.values) #shape (20480)
    print("Plot zonal average")
    # Create latitude bins (2-degree resolution)
    lat_bins = np.arange(-90, 91, 2)
    lat_centers = (lat_bins[:-1] + lat_bins[1:]) / 2
    
    # Compute zonal means by binning
    zonal_means = np.full(len(lat_centers), np.nan)
    for i, center in enumerate(lat_centers):
        mask = (clat >= lat_bins[i]) & (clat < lat_bins[i+1])
        if np.any(mask):
            zonal_means[i] = np.mean(data[mask])
    
    # Compute zonal means for u-wind by binning
    zonal_means_u = np.full(len(lat_centers), np.nan)
    for i, center in enumerate(lat_centers):
        mask = (clat >= lat_bins[i]) & (clat < lat_bins[i + 1])
        if np.any(mask):
            zonal_means_u[i] = np.mean(u[mask])


    # Create the plot with twin axes
    fig, ax1 = plt.subplots()
    
    # Right axis first: Zonal mean u (red line) - plotted below energy
    ax2 = ax1.twinx()
    line2 = ax2.plot(lat_centers, zonal_means_u, '--', color='red', label=r'$u$',zorder=1)
    ax2.set_ylabel(r'$u$ [ms$^{-1}$]', color='red', fontsize='large')
    ax2.tick_params(axis='y', labelcolor='red')
    
    # Left axis: Energy (black line with circles) - plotted on top
    line1 = ax1.plot(lat_centers, zonal_means, 'o-', color='black', label=r'$E_{gw}$',zorder=2)
    ax1.set_xlabel('Latitude [°]', fontsize='large')
    ax1.set_ylabel(r"$E_{gw}$ [kg m$^{-1}$s$^{-2}$]", fontsize='large', color='black')
    ax1.tick_params(axis='both', labelsize='large')
    ax1.set_xlim(-90, 90)

    #Add vertical lines at given latitudes (x values)
    vlinelist=[53.0,36.6,23.8,11.7,0,-11.7,-23.8,-36.6,-53.0]
    for lat in vlinelist:
        ax1.axvline(x=lat, color='gray', linestyle=':', alpha=0.7, zorder=0)
    
    # Combine legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right')

    # Save the plot
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {fig_path}")

def main_plot_fraction():
    #Define paths to the files, filenames defined by functions
    plotdir=pg.plot_dir+"/decomposition/"
    path_grid=pg.fn_grid_low
    save_path1=pg.fileplot_dir+"Etot-s3d.nc"
    save_path2=pg.fileplot_dir+"Etot-decomposed.nc"

    res1=xr.open_dataset(save_path1)['data'].data
    res2=xr.open_dataset(save_path2)['data'].data

    res=np.log10(res1)/np.log10(res2) #sp3 over decomposed

    figpath=plotdir+"map-Etot-fraction-logsp3d-logdec-nolog.png"
    label=r"log($E_{tot}^{3D}$/m$^2$s$^{-2}$)/log($E_{tot}^{gw}$/m$^2$s$^{-2}$)"
    global_map_energy(path_grid,res,figpath,label) #Two times res to account for positive and negative m

def main_plot_decomposed():
    #Define paths to the files, filenames defined by functions
    datadir_dec=pg.gwsp_dir
    plotdir=pg.plot_dir+"decomposition/"
    av_dir=pg.av_dir
    path_grid=pg.fn_grid_low
    save_path=pg.fileplot_dir+"Etot-decomposed.nc"
    read=True
    grmax=160 #Maximum number of group to be evaluated, max 160
    sign="plus" #Select the gravity wave mode: minus or plus.
    zi=0 #Index of vertical level

    if read:
        res=xr.open_dataset(save_path)['data'].data
    else:
        res=2*read_total_energy_decomposed(datadir_dec,av_dir,path_grid,sign,grmax,zi)
        save_total(2*res,save_path)
    figpath=plotdir+"map-Etot-decomposed-final.pdf"
    label=r"log($E_{gw}$/kg m$^{-1}$s$^{-2}$)"
    global_map_energy(path_grid,np.log10(res),figpath,label) #Two times res to account for positive and negative m

def read_total_energy_decomposed(datadir,av_dir,path_grid,sign,grmax,zi):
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
    #Prepare output array
    results=np.zeros(len(ntri)*(grmax))
    #Process the spectra
    print("Processing the spectra.")
    for gri in range(0,grmax):
        fname=filename_decomposed(sign,gri,decomposed=True)
        ampls,k_all,l_all,omega,maxind,ntri,alt=read_decomposition(datadir,fname)
        for tri_i in range(0,len(ntri)): #tri_i is index to the triangle ntri[tri_i] in the file ds
            amplssub,k,l=select_triangle(ampls,k_all,l_all,maxind,tri_i,zi)
            tri_values=ntri[tri_i]
            ##Evaluate the intrinsic frequency
            freqs={'k':k,'l':l,'omega':omega}
            omega_hat=intrinsic_frequency(freqs,data_av['u'][tri_values],data_av['v'][tri_values])
            ##Apply the function to the spectrum
            data_av1=avarage_subset1d_tri(data_av,tri_values)
            l3d=l[np.newaxis,:,np.newaxis]*np.ones_like(amplssub,dtype=np.float64)
            k3d=k[np.newaxis,np.newaxis,:]*np.ones_like(amplssub,dtype=np.float64)
            mask3=np.logical_not(np.logical_and(k3d==0,l3d==0))
            omega_hat[np.logical_and(omega_hat<2*np.abs(f[tri_values]),omega_hat>-np.abs(2*f[tri_values]))]=np.nan
            omega_hat[np.logical_or(k3d==0,l3d==0)]=np.nan
            r=Etot_from_u_lev(omega_hat,k,l,f[tri_values],data_av1,np.abs(amplssub),sign)
            pars_mult=len(l)*len(k)/wilen #Multiplication by alpha before
            assert np.sum(np.logical_and(k3d==0,l3d==0))==len(omega),"Some problem with k and l = 0"
            s=np.nansum(r[mask3]*pars_mult)
            results[tri_values]=s
            del amplssub,k,l,omega_hat,l3d,k3d,freqs#,mask,mask2
        print("Group "+str(gri)+" processed.")
        del ampls,k_all,l_all,omega,maxind,ntri,alt
    return results


if __name__ == "__main__":
    main_plot_decomposed() #Horizontal map of GW energy
    main_plot_fraction() #Fraction of GW and total energy
    zonal_mean_energyplot() #Zonal average of the previous plot
    main_plot_fraction_upward() #Percentage of upward propagating waves