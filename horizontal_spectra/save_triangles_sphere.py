import time
import numpy as np
import multiprocessing as mp
import gc
import xarray
import numba
import paths_general as pg

def ll_to_xyz(lat,lon,R=1):
    #Converts latitude and longitude to inertia cartesian system with unit radius
    sln = np.sin(lon)
    cln = np.cos(lon)
    slt = np.sin(lat)
    clt = np.cos(lat)
    x = R*cln*clt
    y = R*sln*clt
    z = R*slt
    return x,y,z

def create_list_with_indices(lat_high,lon_high,lat_low_vert,lon_low_vert):
    #Transform the latitudes and longitudess to Cartesian coordinates
    xyz_high=ll_to_xyz(lat_high,lon_high) #x_high,y_high,z_high
    del lat_high,lon_high
    xyz_low=ll_to_xyz(lat_low_vert,lon_low_vert) #x_low,y_low,z_low
    del lat_low_vert,lon_low_vert
    gc.collect()
    print("Coordinates transformed")
    ntri=xyz_low[0].shape[0]
    [x_high,y_high,z_high,x_low,y_low,z_low]=createctypearrs([xyz_high[0],xyz_high[1],xyz_high[2],xyz_low[0],xyz_low[1],xyz_low[2]])
    pool=mp.Pool(64,initializer=init_mp, initargs=(x_high,y_high,z_high,x_low,y_low,z_low))
    ran=np.array(range(0,ntri))
    st=time.time()
    res=pool.map(list_with_indices_1triangle_noargs,ran)
    pool.close()
    pool.join()
    et=time.time()
    print("Elapsed time per triangle "+str((et-st)/ntri))
    #Map evaluation of one triangle without arguments
    return np.array([r[0] for r in res],dtype="object")

def createctypearrs(varlist):
    #Copy variables from varlist to new arrays that can be shared among multiprocessing processes
    result=[]
    for var in varlist:
        X_shape=var.shape
        X = mp.RawArray('d', var.size)
        X_np = np.frombuffer(X, dtype=np.float64).reshape(X_shape)
        np.copyto(X_np, var)
        result.append([X,X_shape])
    return result

def init_mp(x_high,y_high,z_high,x_low,y_low,z_low):
    # Initialisator for  multiprocessing pool
    # A global dictionary storing the variables passed from multiprocessing initializer.
    if not 'var_dict' in globals():
        global var_dict
        var_dict = {}
        var_dict['x_high']    = x_high[0]
        var_dict['x_high_sh'] = x_high[1]
        var_dict['y_high']    = y_high[0]
        var_dict['y_high_sh'] = y_high[1]
        var_dict['z_high']    = z_high[0]
        var_dict['z_high_sh'] = z_high[1]
        var_dict['x_low']    = x_low[0]
        var_dict['x_low_sh'] = x_low[1]
        var_dict['y_low']    = y_low[0]
        var_dict['y_low_sh'] = y_low[1]
        var_dict['z_low']    = z_low[0]
        var_dict['z_low_sh'] = z_low[1]

def list_with_indices_1triangle_noargs(ti):
    #Reshape needed global variables
    [x_high,y_high,z_high,x_low,y_low,z_low]=debuffer(['x_high','y_high','z_high','x_low','y_low','z_low'])
    xyz_high=x_high,y_high,z_high
    xyz_low=x_low,y_low,z_low
    #Do the computations
    return list_with_indices_1triangle(ti,xyz_high,xyz_low)

def debuffer(vartext):
    return [np.frombuffer(var_dict[text], dtype=np.float64).reshape(var_dict[text+'_sh'] ) for text in vartext]

@numba.jit(nopython=True)
def half_plane(xyz0,xyz1,xyz2,xyz_high):
    #Cross product of first two points
    crpr=np.cross(xyz0,xyz1)
    #Scalar product with the third point, get the sign
    dtpr=np.dot(crpr,xyz2)
    #Scalar product with other points
    dtpr_all=np.dot(crpr,xyz_high)
    #Compare the signs
    return dtpr_all*dtpr>0


@numba.jit(nopython=True)
def mask_triangle(xyz0,xyz1,xyz2,xyz_high):
    #Returns boolean array of shape xyz_high[0]
    #The value is True for the point that lie inside the triangle defined by points 1,2 and 3
    h1=half_plane(xyz1,xyz2,xyz0,xyz_high)
    h2=half_plane(xyz2,xyz0,xyz1,xyz_high)
    h3=half_plane(xyz1,xyz0,xyz2,xyz_high)
    return np.logical_and(np.logical_and(h1,h2),h3)

def triangle_vertex_coordinates(xyz,ti,vi):
    return xyz[0][ti,vi],xyz[1][ti,vi],xyz[2][ti,vi]


def list_with_indices_1triangle(ti,xyz_high,xyz_low):
    #Extract the three lat and lons from xyz_low)
    stt=time.time()
    xyz0=np.array(triangle_vertex_coordinates(xyz_low,ti,0))
    xyz1=np.array(triangle_vertex_coordinates(xyz_low,ti,1))
    xyz2=np.array(triangle_vertex_coordinates(xyz_low,ti,2))
    xyz_high=np.array(xyz_high)
    #Do the masking
    mask=mask_triangle(xyz0,xyz1,xyz2,xyz_high)
    ent=time.time()
    print("Done triangle ",ti, " with time "+ str(ent-stt)+" s")
    return mask.nonzero()


def create_indices_list_file(fn_grid_low, fn_grid_high, filepath):
    #Read grids:
    #High-resolution file
    file_high=xarray.open_dataset(fn_grid_high)
    lat_high=file_high.clat
    lon_high=file_high.clon
    #Low-resolution file
    file_low=xarray.open_dataset(fn_grid_low)
    lat_low_vert=file_low.clat_vertices
    lon_low_vert=file_low.clon_vertices
    ct0=time.time()
    #Compute the indices list
    nummask=create_list_with_indices(lat_high,lon_high,lat_low_vert,lon_low_vert)
    ct1=time.time()
    print("Computation of indices took "+str(ct1-ct0)+" s")

    #Save it to the file
    save_list_with_indices(nummask,filepath)

def save_list_with_indices(list,filepath):
    #Save the list of big triangles with indices of points belonging to the respective triangle (list containing arrays of different length)
    np.save(filepath, list)
    print("File saved")


if __name__ == "__main__":
    fn_grid_low=pg.fn_grid_low
    fn_grid_high=pg.fn_grid_high
    savepath=pg.triind_file

    #if not os.path.isfile(savepath):
    nummask = create_indices_list_file(fn_grid_low,fn_grid_high, savepath)
