import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib.lines as lines
import matplotlib.ticker as ticker
import matplotlib.tri as tri
import xarray as xr


def apply_mask(triang,x,y, alpha=0.4):
    # Mask triangles with sidelength bigger some alpha
    #Source: https://stackoverflow.com/questions/42426095/matplotlib-contour-contourf-of-concave-non-gridded-data
    triangles = triang.triangles
    # Mask off unwanted triangles.
    xtri = x[triangles] - np.roll(x[triangles], 1, axis=1)
    ytri = y[triangles] - np.roll(y[triangles], 1, axis=1)
    maxi = np.max(np.sqrt(xtri**2 + ytri**2), axis=1)
    # apply masking
    triang.set_mask(maxi > alpha)


def plot_2D_contourf(x,y,var,plot_dir,filename):
    triang=tri.Triangulation(x, y)
    apply_mask(triang,x,y, alpha=25)
    #lev=np.linspace(-1,1,14)
    cf=plt.tricontourf(triang,var[0,0,:],levels=14, cmap="RdBu_r")
    cbar=plt.colorbar(cf)
    cbar.set_label(r'$u$ [ms$^{-1}$]',size=15)
    cbar.ax.tick_params(labelsize=15)
    plt.xlabel(r"$x$ [km]",size=15)
    plt.ylabel(r"$y$ [km]",size=15)
    plt.xticks(size=15)
    plt.yticks(size=15)
    plt.savefig(plot_dir+filename, bbox_inches='tight')
    plt.close()

def get_last2d(data):
    if data.ndim <= 2:
        return data
    slc = [0] * (data.ndim - 2)
    slc += [slice(None), slice(None)]
    return data[slc]

def plot_2D_with_lines(grid,icondata,x1,x2,y1,y2,plot_dir,filename):
    fig,ax2=plt.subplots(nrows=1)
    ax2.tricontourf(grid.clon,grid.clat,get_last2d(icondata.var))
    ax2.plot(grid.clon, grid.clat, 'ko', ms=3)
    max=100
    i=11
    x0=grid.clon[i]
    y0=grid.clat[i]
    ax2.add_line(lines.Line2D([x0-x1*max,x0+x1*max],[y0-y1*max,y0+y1*max]))
    ax2.add_line(lines.Line2D([x0-x2*max,x0+x2*max],[y0-y2*max,y0+y2*max]))
    ax2.set_xlim(np.min(grid.clon), np.max(grid.clon))
    ax2.set_ylim(np.min(grid.clat), np.max(grid.clat))
    plt.savefig(plot_dir+filename)
    plt.close()

def plot_transformed_points(lontr,lattr,plot_dir,filename):
    #2D after transformation
    fig,ax2=plt.subplots(nrows=1)
    ax2.plot(lontr, lattr, 'ko', ms=1)
    plt.xlabel(r"$x$ [km]")
    plt.ylabel(r"$y$ [km]")
    plt.savefig(plot_dir+filename)
    plt.close()

def plot_field_reconstruction(plot_dir,filenameor,filenamerec,lat,lon,original,  data_recons):
    triang=tri.Triangulation(lon,lat)
    apply_mask(triang,lon,lat, alpha=25)
    plt.tricontourf(triang,original[0,0,:],levels=14, cmap="RdBu_r")
    plt.colorbar()
    plt.savefig(plot_dir+filenameor)
    plt.close()
    print("Original field plot saved.")
    plt.tricontourf(triang,data_recons[0,0,:],levels=14, cmap="RdBu_r")
    plt.colorbar()
    plt.savefig(plot_dir+filenamerec)
    plt.close()
    print("Field reconstruction plot saved.")

def plot_1d_spectrum_wavenumber(ktr,ltr,freqs,nhi,nhj,plot_dir,varname,filename):
    sizeK=np.sqrt(ktr**2+ltr**2)
    maxK=min(max(ktr),max(ltr))
    minK=min(sizeK)#Always 0
    #number of values should be proportional to number of frequencies in each direction
    num=min(nhj//2,nhi) #nhj=21,nhi=11
    dK=(maxK-minK)/(num-1)
    kvec=np.linspace(minK,maxK,num)
    resspec=np.zeros((num)) 
    for i,K in enumerate(kvec):
        mask=np.logical_and(sizeK>K-dK/2,sizeK<K+dK/2)
        resspec[i]=np.sum(freqs[mask])
    plt.loglog((2*math.pi/kvec[1:]),resspec[1:])

    #add slopeline
    xmin=np.log10(22)
    ymin=-1.3 
    dy=1
    slope=5.0/3 #plus because of the invert_xaxis below
    xmax=xmin+dy/slope
    ymax=ymin+dy
    plt.plot(np.exp([np.log(10)*xmin, np.log(10)*xmax]), np.exp([np.log(10)*ymin, np.log(10)*ymax]), 'black', linestyle='dotted')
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
    plt.savefig(plot_dir+filename, bbox_inches='tight')
    plt.close()
    print("1D spectrum saved.")

def plot_1d_spectrum_wavenumber_lessargs(ktr,ltr,freqs,mult_ny,plot_dir,varname,filename):
    #Version for structured ks and ls, would not work with the transformation
    kk,ll=np.meshgrid(ktr,ltr)
    kflat,lflat=kk.flatten(),ll.flatten()
    plot_1d_spectrum_wavenumber(kflat,lflat,freqs,len(ktr)//2,len(ltr),plot_dir,varname,filename)

def plot_horizontal_amplitudes(plot_dir, filename, ktr, ltr, z):
    plt.tripcolor(ktr,ltr,z)
    plt.colorbar()
    plt.xlabel("k")
    plt.ylabel("l")
    plt.savefig(plot_dir+filename)
    plt.close()
    print("Horizontal amplitude plot saved.")

def plot_horizontal_amplitudes_regular(plot_dir, filename, k, l, z):
    cl=plt.pcolormesh(k,l,z,cmap="plasma")
    #plt.contourf(k,l,z)
    cbar=plt.colorbar(cl)
    cbar.set_label(r'log($|\hat{u}|^2$)',size=15)
    cbar.ax.tick_params(labelsize=15)
    plt.xlabel(r"$k$ [rad km$^{-1}$]",size=15)
    plt.ylabel(r"$l$ [rad km$^{-1}$]",size=15)
    plt.xticks(size=15)
    plt.yticks(size=15)
    plt.savefig(plot_dir+filename, bbox_inches='tight')
    plt.close()
    print("Horizontal amplitude plot saved.")


def plots_after_computation(ktr_phys,ltr_phys,freqs,mult_ny,transform,varname,plot_dir,toname):
    zex=np.real(freqs*np.conjugate(freqs))
    znd=np.log10(zex)
    z=znd.flatten()
    kk,ll=np.meshgrid(ktr_phys,ltr_phys)
    ktr_phys2D,ltr_phys2D=kk.flatten(),ll.flatten()
    if transform:
        plot_horizontal_amplitudes(plot_dir, "testfrequenciesnho"+toname+".png", ktr_phys2D, ltr_phys2D, z[0,0,:])
    else:
        plot_horizontal_amplitudes_regular(plot_dir, "testfrequenciesnho"+toname+".pdf",ktr_phys,ltr_phys, znd[0,0,...])

    if not transform:
        plot_1d_spectrum_wavenumber_lessargs(ktr_phys,ltr_phys,zex[0,0,...].flatten(),mult_ny ,plot_dir,varname,"1dspectrumnho-wavenr"+toname+".pdf")
