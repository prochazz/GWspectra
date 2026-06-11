import numpy as np
import xarray as xr
import matplotlib.pyplot as plt 
import matplotlib.ticker as ticker
import math
import paths_general as pg

def read_energy_1d(nr_groups, timestep, begfilename, begfilename2, directory, directory2):
    ress=[]
    tris=[]
    kvec=None

    for group in range(0,nr_groups):
        print("Working on group ",group)
        path=directory+begfilename+str(group)+"_"+timestep+".nc"
        path2=directory2+begfilename2+str(group)+"_"+timestep+".nc"
        ds=xr.open_dataset(path)
        ds2=xr.open_dataset(path2)
        #alt=ds["z"].data #z
        ntri=ds["ntri"].data #ntri
        assert len(ntri)==128
        k=ds["k"].data #ntri,nk
        l=ds["l"].data #ntri,nl
        dkdl=(k[0,1]-k[0,0])*(l[0,1]-l[0,0])
        #maxind=ds["max_ind"][:,:].data #(ntri,dims)
        zi=0 #Top altitude index
        #Calculate transform of divergence and vorticity
        u_four=  ds["ampls_real"][:,zi,:,:,:].data + 1j* ds["ampls_imag"][:,zi,:,:,:].data ##time (last) , z (selected),ntri,l,k
        v_four= ds2["ampls_real"][:,zi,:,:,:].data + 1j*ds2["ampls_imag"][:,zi,:,:,:].data
        energy_2d=np.real(u_four*u_four.conjugate()+v_four*v_four.conjugate())/2
        energy_2d_flat=energy_2d.reshape(*energy_2d.shape[:-2], -1)
        ik, il = np.meshgrid(np.arange(k.shape[1]), np.arange(l.shape[1]), indexing='xy')
        ik = ik.ravel()   # length nk*nl
        il = il.ravel()
        kflat = k[:, ik]
        lflat = l[:, il]
        sizeK=np.sqrt(kflat**2+lflat**2)
        if not hasattr(kvec, 'shape'):
            #If the axes to which will be interpolated is not defined yet
            #maxK=max(sizeK)
            maxK=min(np.nanmax(kflat),np.nanmax(lflat))
            minK=np.nanmin(sizeK)#Always 0
            #number of values should be proportional to number of frequencies in each direction
            num=11#min(maxind[0,:]) #Should be something around 11
            dK=(maxK-minK)/(num-1)
            kvec=np.linspace(minK,maxK,num)
        resspec = np.zeros((energy_2d.shape[0], energy_2d.shape[1], kvec.shape[0]), dtype=energy_2d.dtype)
        for i,K in enumerate(kvec):
            mask=np.logical_and(sizeK>K-dK/2,sizeK<K+dK/2)
            resspec[:,:,i]=np.nansum(energy_2d_flat*mask[None,:,:],axis=-1)
            Arec=np.sum(mask,axis=1)*dkdl
            Aring=math.pi*((K+dK/2)**2-(K-dK/2)**2)
            resspec[:,:,i]=resspec[:,:,i]*Aring/Arec[None,:] #Acount for irregular distribution of points in the rings
        #Write ks,ls maxind and the ampls to a common file
        ress.append(np.nanmean(resspec,axis=0))#Time average => shape ntri,len(kvec)
        tris.append(ntri)
    result=np.concatenate(ress,axis=0)
    triangles=np.concatenate(tris)
    return kvec,result,triangles

def average_energy_plot(kvec,resspec,plotdir):
    filename="first_average_test.png"
    plt.loglog((2*math.pi/kvec[1:]),np.average(resspec[:,1:],axis=0))
    
    #add slopeline
    xmin=np.log10(22)
    ymin=-1.3 
    dy=1
    slope=5.0/3 #plus because of the invert_xaxis below
    xmax=xmin+dy/slope
    ymax=ymin+dy
    plt.plot(np.exp([np.log(10)*xmin, np.log(10)*xmax]), np.exp([np.log(10)*ymin, np.log(10)*ymax]), 'black', linestyle='dotted')
    
    #add slopeline
    xmin=np.log10(22)
    ymin=-1.3 
    dy=5
    slope=3 #plus because of the invert_xaxis below
    xmax=xmin+dy/slope
    ymax=ymin+dy
    plt.plot(np.exp([np.log(10)*xmin, np.log(10)*xmax]), np.exp([np.log(10)*ymin, np.log(10)*ymax]), 'black', linestyle='densely dotted')
    
    ax = plt.gca()
    ax.set_xticks([200,100,70, 50, 30])
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    if np.amin(resspec[1:])<0.05:
        ax.set_yticks([0.01, 0.05, 0.1,0.5])
    else:
        ax.set_yticks([ 0.05, 0.1,0.5])
    ax.get_yaxis().set_major_formatter(ticker.ScalarFormatter())
    plt.xlabel(r"$\lambda_h$ [km]",size=15)
    plt.ylabel(r"$|\hat{"+varname+"}|^2_{1D}$ [m$^2$s$^{-2}$]",size=15)
    plt.xticks(size=15)
    plt.yticks(size=15)
    plt.gca().invert_xaxis()
    plt.savefig(plotdir+filename, bbox_inches='tight')
    plt.close()
    print("1D spectrum saved.")

def groups_energy_plot(kvec,specs,bounds,plotdir):
    filename="slope_1D_3groups.pdf"
    lsts=["-","--","-."]
    colors=['0','0','0']
    for i in range(0,len(bounds)-1):
        lab="("+str(bounds[i])+"; "+str(bounds[i+1])+")"
        plt.loglog((2*math.pi/kvec[1:]),specs[i][1:],label=lab,color=colors[i],linestyle=lsts[i])
    plt.legend(loc='lower left',fontsize=12)
    #add slopeline
    xmin=np.log10(22)
    ymin=-1.3 
    dy=1
    slope=5.0/3 #plus because of the invert_xaxis below
    xmax=xmin+dy/slope
    ymax=ymin+dy
    plt.plot(np.exp([np.log(10)*xmin, np.log(10)*xmax]), np.exp([np.log(10)*ymin, np.log(10)*ymax]), 'black', linestyle='dotted')
    plt.text(np.exp([np.log(10)*xmax]),np.exp(np.log(10)*ymax),"-5/3",fontsize=12)
    ##add slopeline - possibility to add -3 slope 
    #xmin=np.log10(22)
    #ymin=-1.3 
    #dy=1
    #slope=3 #plus because of the invert_xaxis below
    #xmax=xmin+dy/slope
    #ymax=ymin+dy
    #plt.plot(np.exp([np.log(10)*xmin, np.log(10)*xmax]), np.exp([np.log(10)*ymin, np.log(10)*ymax]), 'black', linestyle='solid')
    ax = plt.gca()
    ax.set_xticks([200,100,70, 50, 30])
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    if np.amin(resspec[1:])<0.05:
        ax.set_yticks([0.01, 0.05, 0.1,0.5])
    else:
        ax.set_yticks([ 0.05, 0.1,0.5])
    ax.get_yaxis().set_major_formatter(ticker.ScalarFormatter())
    plt.xlabel(r"$\lambda_h$ [km]",size=12)
    plt.ylabel(r"$(|\hat{u}|^2+|\hat{v}|^2)_{1D}$ [m$^2$s$^{-2}$]",size=12)
    plt.xticks(size=12)
    plt.yticks(size=12)
    plt.gca().invert_xaxis()
    plt.savefig(plotdir+filename, bbox_inches='tight')
    plt.close()
    print("1D spectrum saved.")

def divide_triangles_to_groups(fn_grid_low, bounds):
    grid=xr.open_dataset(fn_grid_low)
    lat=np.rad2deg(grid.clat.data)
    #Divide triangles into groups with latitudes (-90,-60), (-60,-30), (-30, 0),...
    latgroups=np.empty(len(lat),dtype="int") 
    for i in range(0,len(bounds)-1):
        latgroups[np.logical_and(lat>bounds[i],lat<bounds[i+1])]=i
    return latgroups

def average_energy_bounds(resspec,tris,fn_grid_low,bounds):
    groups=divide_triangles_to_groups(fn_grid_low,bounds)
    assert (tris[1:]-tris[:-1]==1).all(), "spectra must be sorted"
    specs=[]
    for i in enumerate(bounds[:-1]):
        spec=np.nanmean(resspec[groups==i[0],:],axis=0)
        specs.append(spec)
    return specs


if __name__ == "__main__":
    #Plots 1D average of horizontal spectrum of kinetic energy density, together with expected slope
    varname="u"
    nr_groups=160 #total number is 160
    triingr=128 # number of triangles in a group
    directory=pg.horsp_dir+"u"+"/"
    directory2=pg.horsp_dir+"v"+"/"
    begfilename="horsp-u-ny4_group-"
    begfilename2="horsp-v-ny4_group-"
    timestep=pg.dates[0]
    fn_grid_low=pg.fn_grid_low
    plotdir=pg.plot_dir
    bounds=np.array([-90,-30,30,90])
    groups=np.arange(nr_groups)
    #Compute 1D spectra for all groups
    kvec,resspec,tris = read_energy_1d(nr_groups, timestep, begfilename, begfilename2, directory, directory2)
    specs=average_energy_bounds(resspec,tris,fn_grid_low,bounds)
    #Plot the result
    groups_energy_plot(kvec,specs,bounds,plotdir) #1D spectrum plot divided for latitude bands
    average_energy_plot(kvec,resspec,plotdir) #1D spectrum for average energy
    