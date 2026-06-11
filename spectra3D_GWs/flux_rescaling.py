import xarray as xr
import numpy as np
from scipy.stats import ks_2samp,ttest_ind
import numba as nb
import matplotlib.pyplot as plt
from   matplotlib.collections import PolyCollection
from horizontal_spectra.transformations_d import interpolateplane_2Dfield_gpt,taper_tukey_tri
import horizontal_spectra.subsetdatafunctions_d as dysub
import spectra3D_GWs.average_variables as av
import cartopy.crs as ccrs
import paths_general as pg

def test_averages_noread(fn_grid_low,var,figpath,label):
    gridfil=xr.open_dataset(fn_grid_low)
    clon = np.rad2deg(gridfil.clon.values)
    clat = np.rad2deg(gridfil.clat.values)
    clon_vertices = np.rad2deg(gridfil.clon_vertices.values)
    clat_vertices = np.rad2deg(gridfil.clat_vertices.values)

    #-- set contour levels, labels
    ncells, nv = clon_vertices.shape[0], clon_vertices.shape[1]
    #varMin, varMax, varInt = -25, 60, 5
    varMin=np.nanmin(var)
    varMax=np.nanmax(var)
    print("Minimum ",varMin)
    print("Maximum ",varMax)
    varNum=24+8
    dx=(varMax-varMin)/varNum
    levels=np.linspace(varMin-dx,varMax+dx,varNum+1)
    nlevs  = levels.size
    #labels = ['{:.2f}'.format(x) for x in levels]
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
                        format='%0.1f', 
                        shrink=0.8,
                        pad=0.04,
                        aspect=30,
                        )
    plt.setp(cbar.ax.get_xticklabels()[::2], visible=False)
    cbar.ax.tick_params(axis='x', labelrotation=30)
    cbar.set_label(label)
    plt.savefig(figpath,dpi=300)

@nb.jit(nopython=True)
def temp_to_potential_temp(pres,temp):
    p0=100000 #1000 hPa
    Rcp=0.286 #R/c_p
    temp[:]=temp*(p0/pres)**Rcp

@nb.jit(nopython=True)
def all_pottemp_to_b(T,thetabar):
    g=9.81
    T[...]=-g*(T-thetabar)/thetabar

def compute_buoyancy_global(p,T):
    #Compute the buoyancy from pressure and temperature by -g theta'/theta_bar, where theta_bar is average over the level
    temp_to_potential_temp(p,T)
    thetabar=np.mean(T,axis=-1)[...,None]
    all_pottemp_to_b(T,thetabar)
    return T

def flux_from_data_deplane(ti=None,var="u"):
    #var also p,b,v,w
    data_dir=pg.data_dir
    
    av_dir=pg.av_dir
    av_filename_beg="average_"
    av_filename_end="-sphere.nc"

    
    fn_coord_high=pg.fn_coord_high
    if ti==None:
        ti=0
    zi=0


    #Read triangle mask:
    tri_list=np.load(pg.triind_file,allow_pickle=True)
    tri_list2,tri_len=av.fillnovalues(tri_list)
    del tri_list

    #Read the coordinates:
    coordf=xr.open_dataset(fn_coord_high)
    x_all=coordf.coord_x.data
    y_all=coordf.coord_y.data

    #Read coordinates of vertices for taper
    fn_grid_low=pg.fn_coord_low
    low_file=xr.open_dataset(fn_grid_low)
    vert_x_all=low_file.coord_x.data
    vert_y_all=low_file.coord_y.data


    #Read u and w from files
    if var=="b":
        fils_p=dysub.listfiles(data_dir,"pres")
        fils_t=dysub.listfiles(data_dir,"temp")
    else:
        fils_p=dysub.listfiles(data_dir,var)
    totsum=0
    if var=='p':
        varr="pres"
    else:
        varr=var
    for i,fil in enumerate(fils_p[:1]):
        
        if var=="b":
            #Compute b from p and t
            var_p=xr.open_dataset(data_dir+fil)["pres"][:,zi,...].data 
            var_t=xr.open_dataset(data_dir+fils_t[i])["temp"][:,zi,...].data
            var_p=compute_buoyancy_global(var_p,var_t)
        else: 
            var_p=xr.open_dataset(data_dir+fil)[varr][:,zi,...].data 

        #Read average variables
        avu=xr.open_dataset(av_dir+av_filename_beg+var+av_filename_end)['var'][:,zi,...].data
        #Create field for results
        result=np.empty(avu.shape[1])

        #Average flux on the triangles
        for tri in range(0,avu.shape[1]):
            subtri=tri_list2[tri][0:tri_len[tri]]
            coord_x=x_all[subtri]
            coord_y=y_all[subtri]
            vert_x=vert_x_all[tri,:]
            vert_y=vert_y_all[tri,:]
            r=0
            for ti1 in range(ti,ti+1):
                subvar=var_p[ti1-ti,subtri]
                avv=np.average(subvar)
                plane=interpolateplane_2Dfield_gpt(coord_x,coord_y,subvar-avv)+avv
                #Test also tapering:
                dat2=taper_tukey_tri(subvar-plane,coord_x,coord_y,vert_x,vert_y,0.2)
                plane2=interpolateplane_2Dfield_gpt(coord_x,coord_y,dat2)
                r=r+np.sum((dat2-plane2)**2)
                del plane,subvar
            result[tri]=r
        totsum=totsum+result[0]
        ti=ti+var_p.shape[0]
        print("File "+fil+" finished with sum "+str(result[0]))  
    return result

def horspfname_date(group_id,date,varname):
    return "horsp-"+varname+"-ny4_group-"+str(group_id)+"_"+date+".nc" 

def horizontal_sp_flux(ti=None,varname="u"):
    data_dir=pg.horsp_dir+varname+'/'

    max_gr=160
    if ti==None:
        ti=10
    zi=0
    ntr=0 

    dates=pg.dates
    #Create field for results
    filu=horspfname_date(ntr,dates[0],varname)
    tv=xr.open_dataset(data_dir+filu)["ampls_real"]
    ntri=tv.shape[2]
    nl=tv.shape[3]
    nk=tv.shape[4]
    result=np.zeros((max_gr*ntri))
    for gri in range(0,max_gr):
        #Read u and w from files
        filu=horspfname_date(gri,dates[0],varname)
        ds=xr.open_dataset(data_dir+filu)
        varu=ds["ampls_real"]+ds["ampls_imag"]*1j #time, z, ntri,l,k
        varu=varu[ti,zi,...].data 
        k=ds['k'].data #ntri,nk
        l=ds['l'].data #ntri,nl

        maxind=ds["max_ind"].data #ntri,dims

        #Average flux on the triangles
        for tri in range(0,varu.shape[0]):
            [maxik,maxil]=maxind[tri,:]
            k1=k[tri,:maxik]
            l1=l[tri,:maxil]
            kk,ll=np.meshgrid(k1,l1)
            mask=np.logical_not(np.logical_and(kk==0,ll==0))
            result[gri*varu.shape[0]+tri]=np.sum(np.absolute(varu[tri,:maxil,:maxik][mask])**2)#+(varw[subtri]-avw[tri])**2)

    pars_mult=nk*nl
    return result*pars_mult

def compute_alphas():
    #Compute fraction between flux from horizontal spectrum and from data
    #Time instant (=time file) is hardcoded in the flux computation functions. 
    var="p" #u,v,w,p,b
    for ti in range(0,1):

        res_data=flux_from_data_deplane(ti,var)
        print("Fluxes from data calculated.")

        res_horsp=horizontal_sp_flux(ti,var)  
        print("Fluxes from horizontal spectra calculated.")
        
        alpha2=res_horsp/res_data
    savepath=pg.dir_alpha+'alpha_'+var+var+'_t0_notaper.nc'
    fn_grid_low=pg.fn_grid_low
    save_alphas(alpha2,savepath)

    figpath=pg.plot_dir+"/horizontal-tests/"+"test_"+var+var+"_hist_corrhorsp_t0-COBYLA.png"
    fn_grid_low=pg.fn_grid_low
    label=r"$\alpha$"
    plot_alpha_hist(alpha2,figpath,label)
    figpath=pg.plot_dir+"horizontal-tests/"+"test_"+var+var+"_alpha_corrhorsp_t0-COBYLA.png"
    test_averages_noread(fn_grid_low,np.sqrt(alpha2),figpath,label) #Approximately *144 to have all days

def save_alphas(alpha,path):
    ds=xr.Dataset( data_vars=dict(
        alpha=(["ntri"], alpha),),
        attrs=dict(description="Fraction between fluxes from spectra and fluxes from data."),
        )
    ds.to_netcdf(path)

def hist_alphas_nocompute():
    var="b"
    file1=pg.dir_alpha+'alpha_'+var+var+'_t0_notaper.nc'
    alpha2=xr.open_dataset(file1).alpha.data
    print("Var1 read.")
    figpath=pg.plot_dir+"/horizontal-tests/"+"test_"+var+var+"_hist_corrhorsp_t0-COBYLA-nomult.png"
    label=r"$\alpha$"
    plot_alpha_hist(np.sqrt(alpha2),figpath,label,mult=1)

def plot_alpha_hist(data,figpath,label,mult=16):
    plt.hist(data*mult,density=True,bins=20,color="darkorange")
    av=np.average(data*mult)
    med=np.median(data*mult)
    plt.axvline(x=med, label="median "+str(round(med,2)),color="black")
    plt.axvline(x=av, label="average "+str(round(av,2)),color="black",ls='--')
    plt.legend()
    plt.xlabel(str(mult)+label)
    plt.savefig(figpath)
    plt.close()
    print("Plot finished.")

def test_distributions():
    file1=pg.dir_alpha+'alpha_pp_t0_notaper.nc'
    file2=pg.dir_alpha+'alpha_pp_t40_notaper.nc'
    var1=xr.open_dataset(file1).alpha.data
    print("Var1 read.")
    var2=xr.open_dataset(file2).alpha.data
    print("Var2 read.")
    stat=ks_2samp(var1, var2)
    print("Kolmogorov test: ",stat)
    stat=ttest_ind(var1,var2,equal_var="True")
    print("Student t-test: ",stat)
    stat=ttest_ind(var1,var2,equal_var="False")
    print("Welch t-test: ",stat)
    print("Mean of var1 is: ",np.mean(var1))
    print("Mean of var2 is: ",np.mean(var2))

if __name__ == "__main__": 
    compute_alphas()
    hist_alphas_nocompute()
    test_distributions()