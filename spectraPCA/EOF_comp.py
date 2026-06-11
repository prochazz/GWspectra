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
    av_time_space = np.nanmean(data, axis=0)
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

def PCA_days_as_samples(dir_dec,fileslide,savedir):
    for groupnr in range(10):
        intdatas=[]
        for slide in fileslide:
            intrpath=dir_dec[0]+"interp-alt0-fileslide_"+str(slide)+"-regroup-"+str(groupnr)+".nc"
            k, l, m, intdata, time,ntri = read_interp_data(intrp_path=intrpath)
            intdatas.append(np.log10(intdata[[0],...]+1)) #shape (12, 2048, 10, 11, 24), take only the first time
        intdata_mer=np.concatenate(intdatas, axis=0)
        intdata_mer=intdata_mer[:,:,:,:,:]
        intdata_res, sh = reshape_data(intdata_mer)
        data = fill_nan_daily(data=intdata_res)
        avrage, eigvecs, eigvals = PCA_fun_daily(data=data, shape=sh)
        print(f"shape of mean {avrage.shape}")
        save_eigvals_vects_daily(eigvals=eigvals, eigvects=eigvecs, avrage=avrage, k=k, l=l, m=m, savedir=savedir, groupnr=groupnr)

def save_eigvals_vects_daily(eigvals, eigvects, avrage,k, l, m, savedir, groupnr):
    print(m)
    ds=xr.Dataset(
        data_vars=dict(
            eigenvalues=(["neig"], eigvals),
            eigenvectors=(["neig","l","k","m"],eigvects),
            avrage = (["l","k", "m"], avrage)
        ),
        coords=dict(
            neig=np.arange(len(eigvals)), #Indices of the original triangles
            k=k[:],
            l=l[:],
            m=m[:],
        ),
        attrs=dict(description="Eigenvalues and eigenvectors from the PCA"),
        )
    ds.to_netcdf(savedir+"pca_new_eigen_group_"+str(groupnr)+".nc")

def PCA_fun_daily(data, shape):
    # shape expected like (_, _, 10, 11, 24) so that shape[2]*shape[3]*shape[4] == n_features
    n_features = data.shape[1]
    k, l, m = shape[2], shape[3], shape[4]
    assert k * l * m == n_features, "Feature count must equal k*l*m"

    # Fit PCA
    pca = PCA()  # or PCA(n_components=..., svd_solver='randomized')
    pca.fit(data)

    # Mean reshaped back
    avrage = pca.mean_.reshape(k, l, m)

    # Eigenvalues
    eigvals = pca.explained_variance_

    # Number of components actually produced
    n_components = pca.components_.shape[0]

    # Allocate eigenvectors (components reshaped)
    eigvecs = np.empty((n_components, k, l, m), dtype=pca.components_.dtype)

    # Fill per-component
    for i in range(n_components):
        eigvecs[i] = pca.components_[i].reshape(k, l, m)

    return avrage, eigvecs, eigvals

if __name__ == "__main__":
    dir_dec_nolog=EOFpaths.vint_dir
    fileslide=[0,12, 24, 36, 48, 60, 72]
    dir_dec=[dir_dec_nolog]
    savedir=EOFpaths.pca_dir
    fileslide=[0,12, 24, 36, 48, 60, 72]
    PCA_days_as_samples(dir_dec,fileslide,savedir)