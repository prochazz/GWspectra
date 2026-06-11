import numpy as np
import xarray as xr
from spectraPCA import EOFpaths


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
    #intdata_rot = np.transpose(intdata,(0, 4, 1, 2, 3)) # reshape into (nz, nm, ntri, nl, nk)
    #data = intdata[:, 0, ...] # (ntime, ntri, l, k, m)
    sh = intdata.shape
    sh_new = sh[:2]+(sh[2]*sh[3]*sh[4],)
    intdata_res = np.reshape(intdata, sh_new)
    sh2 = intdata_res.shape
    n_smaples = sh2[0]*sh2[1]
    data_res = intdata_res.reshape(n_smaples, sh2[2])
    return data_res, sh

def compute_avrgae_save(groupnr, file_slide):
    dir_dec = EOFpaths.vint_dir
    intrpath = dir_dec+"interp-alt0-fileslide_" + str(file_slide) +"-regroup-"+str(groupnr)+".nc"
    savedir = EOFpaths.avsp_dir
    save_dir_filled_action = EOFpaths.action_dir
    k, l, m, intdata, time, ntri = read_interp_data(intrp_path=intrpath)
    intdata_res, sh = reshape_data(intdata)
    data = fill_nan_daily(data=intdata_res)
    data = np.log10(data)
    save_interp_filled_action(time=time, ntri=ntri, l=l, k=k, m=m, data=data, file_slide=file_slide, savedir=save_dir_filled_action, groupnr=groupnr)
    data = data.T
    print(f"shape of data {data.shape}")
    avrage = np.mean(data, axis=1)
    print(f'shape of avargae: {avrage.shape}')
    avg = avrage.reshape(len(l), len(k), len(m))
    save_avrage(avg, k, l, m, savedir, file_slide, time, groupnr)

def save_avrage(avg, k, l, m, savedir, file_slide, time, groupnr):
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
    ds.to_netcdf(savedir+"avarage-action-window-file-slide_" + str(file_slide) + "-group-" + str(groupnr)  + ".nc")

def save_interp_filled_action(time, ntri, l, k, m, data, groupnr, file_slide, savedir):

    data = np.reshape(data, (len(time), len(ntri), len(l), len(k), len(m)))
    ds = xr.Dataset(
        data_vars={
            "data": (["time", "ntri", "l", "k", "m"], data)
        },
        coords={
            "time": time,
            "ntri": ntri,
            "l": l,
            "k": k,
            "m": m,
        },
        attrs={"description": "interpolated wave action density with filled data"},
    )
    ds.to_netcdf(savedir + f"projected_data_fileslide-{file_slide}-group-{groupnr}.nc")
