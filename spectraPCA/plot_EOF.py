from spectraPCA import EOFpaths
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import paths_general as pg

def nearest_index(vec,val):
    return np.argmin(np.absolute(vec-val))

def plot_eignum_evol(plotdir,spfile_beg,spfile_end):
    targ0=0.95
    targ1=0.9
    targ2=0.8
    res0=np.zeros(10)
    res1=np.zeros(10)
    res2=np.zeros(10)
    for i in range(0,10):
        spfile=spfile_beg+str(i)+spfile_end
        ds=xr.open_dataset(spfile)
        eigv=ds.eigenvalues.data
        perc=np.cumsum(eigv)/np.sum(eigv)
        res0[i]=nearest_index(perc,targ0)
        res1[i]=nearest_index(perc,targ1)
        res2[i]=nearest_index(perc,targ2)
    plt.plot(res0, 'o--', label=str(int(targ0*100))+" %")  # circle markers and dashed line
    plt.plot(res1, '^--', label=str(int(targ1*100))+" %")  # triangle markers and dashed line
    plt.plot(res2, 's--', label=str(int(targ2*100))+" %")  # square markers and dashed line
    plt.ylabel("Number of modes")
    plt.xlabel("Group number")
    plt.legend()
    plt.savefig(plotdir+"eigvec_plot_Np1_NaN2_no0-newm2.pdf")
    


if __name__ == "__main__":
    plotdir=pg.plot_dir+"pca/daily3/"
    spfile=EOFpaths.pca_dir+"pca_new_eigen_group_0.nc"
    spfile_beg=EOFpaths.pca_dir+"pca_new_eigen_group_"
    spfile_end=".nc"
    plot_eignum_evol(plotdir,spfile_beg,spfile_end) #number of modes needed to represent variability