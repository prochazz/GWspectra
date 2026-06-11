from spectraPCA import EOFpaths
import numpy as np
import xarray as xr
from sklearn.decomposition import PCA

def read_interp_data(intrp_path):
    ds = xr.open_dataset(intrp_path)
    k = ds.k.data
    l = ds.l.data
    m = ds.m.data
    intdata = ds.data.data
    time = ds.time.data
    ntri = ds.ntri.data
    return k, l, m, intdata, time, ntri

def reshape_data(intdata):
    sh = intdata.shape
    sh_new = sh[:2]+(sh[2]*sh[3]*sh[4],)
    intdata_res = np.reshape(intdata, sh_new)
    sh2 = intdata_res.shape
    n_smaples = sh2[0]*sh2[1]
    data_res = intdata_res.reshape(n_smaples, sh2[2])
    return data_res, sh

def fill_nan_daily(data):
    data_masked = np.ma.masked_invalid(data)
    for klmi in range(data_masked.shape[1]):
        whinvalid = data_masked[:, klmi].mask
        av = data_masked[:, klmi].mean()
        if not np.ma.is_masked(av):
            data_masked[whinvalid, klmi].mask = False
            data_masked[whinvalid, klmi] = av
        else:
            print("Whole group of nans.")
    data = data_masked.filled(np.nan)
    return data

def PCA_recons_days_as_samples(dir_dec,fileslide,savedir,nmax):
    for groupnr in range(10):
        intdatas=[]
        for slide in fileslide:
            intrpath=dir_dec[0]+"interp-alt0-fileslide_"+str(slide)+"-regroup-"+str(groupnr)+".nc"
            k, l, m, intdata, time,ntri = read_interp_data(intrp_path=intrpath)
            intdatas.append(np.log10(intdata[[0],...]+1))
        intdata_mer=np.concatenate(intdatas, axis=0)
        intdata_res, sh = reshape_data(intdata_mer)
        data = fill_nan_daily(data=intdata_res)
        avrage= PCA_fun_daily_reconst(data=data, shape=sh,nmax=nmax)
        avrage=avrage[0,...]#Take only the first spectrum as an example
        print(f"shape of mean {avrage.shape}")
        save_avrage(avrage, k=k, l=l, m=m, savedir=savedir, groupnr=groupnr,time=time,nmax=nmax)

def save_avrage(avg, k, l, m, savedir, time, groupnr,nmax):
    ds=xr.Dataset(
        data_vars=dict(
            avrage = (["l","k", "m"], avg)
        ),
        coords=dict(
            k=k[:],
            l=l[:],
            m=m[:],
            time = time[:]
        ),
        attrs=dict(description="Eigenvalues and eigenvectors from the PCA"),
        )
    ds.to_netcdf(savedir+"zero-reconstruction-window-group-" + str(groupnr)  +"-max-"+str(nmax)+".nc")


def PCA_fun_daily_reconst(data, shape, nmax):
    k, l, m = shape[2], shape[3], shape[4]
    n_features = data.shape[1]
    assert k * l * m == n_features, "Feature count must equal k*l*m"

    pca = PCA()
    pca.fit(data)

    X_centered = data - pca.mean_
    scores = X_centered @ pca.components_[:nmax].T
    recon = scores @ pca.components_[:nmax] + pca.mean_

    reconstruction = recon.reshape(data.shape[0], k, l, m)
    return reconstruction

if __name__ == "__main__":
    dir_dec_nolog=EOFpaths.vint_dir
    dir_dec=[dir_dec_nolog]#With the new scaling
    savedir=EOFpaths.rec_dir
    fileslide=[0,12, 24, 36, 48, 60, 72]
    nmax=200 #How many modes should be used
    PCA_recons_days_as_samples(dir_dec,fileslide,savedir,nmax)