import numpy as np
import xarray as xr
import math
from horizontal_spectra.save_triangles_sphere import ll_to_xyz
import time
import gc
import paths_general as pg

def readclatclon(fn):
    fil_high=xr.open_dataset(fn)
    return fil_high.clon.data,fil_high.clat.data

def readlatlon_vertices(fn):
    fil_low=xr.open_dataset(fn)
    return fil_low.clon_vertices.data,fil_low.clat_vertices.data

def fillnovalues(tri_list):
    #Input is list of big triangle, each containing a list of indices to small triangles inside this big triangle
    #Output is a 2d array, s.t. tl2[i] is the list of triangles inside triangle i, supplemented by value -1 where no values are present
    #The second output is the array with maximal indices.
    shapes=[len(tr) for tr in tri_list]
    tl2=np.full((len(tri_list),np.amax(shapes)),-1)
    for ti in range(len(tri_list)): tl2[ti,0:shapes[ti]]=tri_list[ti]
    return np.array(tl2),np.array(shapes)


def triangle_coordinates_vertices(xyz,ti):
    return xyz[0][ti,:],xyz[1][ti,:],xyz[2][ti,:]

def triangle_coordinates_centres(xyz,ti,trilist,trilen):
    triinds=trilist[ti][0:trilen[ti]]
    return xyz[0][triinds],xyz[1][triinds],xyz[2][triinds]

def triangle_coordinate_circumcenter(xyz,ti):
    return xyz[0][ti],xyz[1][ti],xyz[2][ti]

def subtract_points(v1,v2):
    #Computes v2-v1
    return v2[0]-v1[0],v2[1]-v1[1],v2[2]-v1[2]

def point_at_index(v,i):
    #If v contains tuple of vectors, create a tuple of concrete values
    return v[0][i],v[1][i],v[2][i]

def normal_vector(points_low):
    #Unit normal from three points
    dif1=subtract_points(point_at_index(points_low,0),point_at_index(points_low,1))
    dif2=subtract_points(point_at_index(points_low,0),point_at_index(points_low,2))
    n_unnorm=np.cross(np.array(dif2),np.array(dif1),axis=0)
    return n_unnorm/math.sqrt(n_unnorm[0]**2+n_unnorm[1]**2+n_unnorm[2]**2)

def project_to_axis(data,axis):
    return np.transpose(np.dot(np.transpose(np.array(data)),np.array(axis)))/(axis[0]**2+axis[1]**2+axis[2]**2)

def from_global_to_local(global_coords,local_x,local_y,local_z,point_center):
    #Remove point center from the global coordinates
    globc2=subtract_points(point_center,global_coords)
    #Project points to the directions of x, y and z
    x_proj=project_to_axis(globc2,local_x)
    y_proj=project_to_axis(globc2,local_y)
    z_proj=project_to_axis(globc2,local_z)
    assert (np.abs(z_proj)<0.001).all(), "Something went wrong in projecting to the local coordinates"
    return x_proj,y_proj

def normalize(v):
    return v/np.sqrt(np.dot(np.array(v),np.array(v)))


def convert_one_triangle(points_high,points_low,point_center,local_coords):
    #Assumes that the division to the triangles is good enough, so that every point from the high-res grid lies in a different triangle
    #Compute normal to the plane defined by the three vertices of the triangle
    normal=normal_vector(points_low)
    refpoint=point_center#Point, at which the normal is considered
    t=np.transpose(np.dot(np.transpose(np.array(subtract_points(points_high,refpoint))),np.array(normal)))
    proj_coords=points_high[0]+t*normal[0],points_high[1]+t*normal[1],points_high[2]+t*normal[2]
    #Convert the global coordinate system to the coordinates relative to the triangle, so that it can be reduced to two components
    #The x and y coordinates must be computed in a way they head from refpoint to east and north
    er_xyz,elat_xyz,elon_xyz=local_coords

    #Test if everything OK:
    pr=np.dot(np.array(normalize(er_xyz)),np.array(normal))
    assert np.abs(pr-1)<0.01 or np.abs(pr+1)<0.001, "Something went wrong, z axis is not normal to the triangle."
    p1=np.abs(np.dot(np.array(elat_xyz),np.array(elon_xyz)))<0.001 
    p2=np.abs(np.dot(np.array(er_xyz),np.array(elon_xyz)))<0.001
    p3=np.abs(np.dot(np.array(elat_xyz),np.array(er_xyz)))<0.001
    assert p1 and p2 and p3, "The local axes are not perpendicular to each other!"

    x_proj,y_proj=from_global_to_local(proj_coords,elon_xyz,elat_xyz,er_xyz,point_center)
    return x_proj,y_proj

def localcoordinates(lat,lon):
    sln = np.sin(lon)
    cln = np.cos(lon)
    slt = np.sin(lat)
    clt = np.cos(lat)
    er_xyz=radial_vector_xyz(clt,slt,cln,sln)
    elat_xyz=meridional_vector_xyz(clt,slt,cln,sln)
    elon_xyz=zonal_vector_xyz(cln,sln)
    return er_xyz,elat_xyz,elon_xyz

def radial_vector_xyz(clt,slt,cln,sln):
    return clt*cln,clt*sln,slt

def meridional_vector_xyz(clt,slt,cln,sln):
    return -slt*cln,-slt*sln,clt

def zonal_vector_xyz(cln,sln):
    return -sln,cln,np.zeros_like(sln)

def triangle_local_coordinates(local_coords,ti):
    er_xyz,elat_xyz,elon_xyz=local_coords
    er_xyz_sub=point_at_index(er_xyz,ti)
    elon_xyz_sub=point_at_index(elon_xyz,ti)
    elat_xyz_sub=point_at_index(elat_xyz,ti)  
    return er_xyz_sub,elat_xyz_sub,elon_xyz_sub   

def save_xy(x,y,path):
    ds = xr.Dataset(
    data_vars=dict(
        coord_x=(["ntri"], np.array(x,dtype=np.float32)),
        coord_y=(["ntri"], np.array(y,dtype=np.float32)),
    ),
    coords=dict(
        ntri=np.array(range(0,len(x))),
    ),

    attrs=dict(description="Local cartesian coordinates of the triangles."),
    )
    ds.to_netcdf(path)

def save_xy_vertices(x,y,path):
    ds = xr.Dataset(
    data_vars=dict(
        coord_x=(["ntri","vert"], np.array(x,dtype=np.float32)),
        coord_y=(["ntri","vert"], np.array(y,dtype=np.float32)),
    ),
    coords=dict(
        ntri=np.array(range(0,len(x))),
    ),

    attrs=dict(description="Local cartesian coordinates of the triangle vertices."),
    )
    ds.to_netcdf(path)

def prepare_tri_coordinates_projection(fn_triangles, fn_grid_high, fn_grid_low,fn_out):
    #Earth radius as used in ICON
    R=6371.229#km
    st=time.time()
    #Read latitudes and longitudes:
    lon_high,lat_high=readclatclon(fn_grid_high)
    lon_low_vert,lat_low_vert=readlatlon_vertices(fn_grid_low)
    lon_low_c,lat_low_c=readclatclon(fn_grid_low) #Circumcenters of the triangles
    #Read triangle indices:
    tri_list0=np.load(fn_triangles,allow_pickle=True)
    et=time.time()
    print("Reading took "+str(et-st)+" s.")
    st=time.time()
    trilist,trilen=fillnovalues(tri_list0)
    del tri_list0
    #Change latitudes and longitudes to xyz coordinates
    xyz_low_v=ll_to_xyz(lat_low_vert,lon_low_vert,R)
    #x_low,y_low,z_low=xyz_low_v
    del lat_low_vert,lon_low_vert
    xyz_high=ll_to_xyz(lat_high,lon_high,R)
    del lat_high,lon_high
    #x_high,y_high,z_high=xyz_high
    gc.collect()
    #Construct local coordinate systems:
    xyz_low_c=ll_to_xyz(lat_low_c,lon_low_c,R)
    local_coords=localcoordinates(lat_low_c,lon_low_c)  
    et=time.time()
    print("Converting to global coordinates took "+str(et-st)+" s.")
    #Loop over triangles to convert the coordinates
    ntri=len(trilen)
    st=time.time()
    for i in range(0,ntri):
        coord_vertices=triangle_coordinates_vertices(xyz_low_v,i)
        coord_centres=triangle_coordinates_centres(xyz_high,i,trilist,trilen)
        coord_circcenter=triangle_coordinate_circumcenter(xyz_low_c,i)
        local_coords_tri=triangle_local_coordinates(local_coords,i)
        res_x,res_y=convert_one_triangle(coord_centres,coord_vertices,coord_circcenter,local_coords_tri)
        #Save x and y instead of lat and lon
        triinds=trilist[i][0:trilen[i]]
        xyz_high[1][triinds]=res_y
        xyz_high[0][triinds]=res_x
    et=time.time()
    print("One loop with time "+str((et-st)/ntri)+" s.")    
    #Save file with resulting x and y (xyz_high 0 and 1)
    save_xy(xyz_high[0],xyz_high[1],fn_out)
    return

def prepare_tri_coordinates_projection_lowres(fn_grid_low,fn_out):
    #Earth radius as used in ICON
    R=6371.229#km
    st=time.time()
    #Read latitudes and longitudes:
    lon_low_vert,lat_low_vert=readlatlon_vertices(fn_grid_low)
    lon_low_c,lat_low_c=readclatclon(fn_grid_low) #Circumcenters of the triangles
    et=time.time()
    print("Reading took "+str(et-st)+" s.")
    st=time.time()
    #Change latitudes and longitudes to xyz coordinates
    xyz_low_v=ll_to_xyz(lat_low_vert,lon_low_vert,R)
    #x_low,y_low,z_low=xyz_low_v
    del lat_low_vert,lon_low_vert
    #x_high,y_high,z_high=xyz_high
    gc.collect()
    #Construct local coordinate systems:
    xyz_low_c=ll_to_xyz(lat_low_c,lon_low_c,R)
    local_coords=localcoordinates(lat_low_c,lon_low_c)  
    et=time.time()
    print("Converting to global coordinates took "+str(et-st)+" s.")
    #Loop over triangles to convert the coordinates
    ntri=xyz_low_c[0].shape[0]
    st=time.time()
    x_all=np.empty((ntri,3))
    y_all=np.empty((ntri,3))
    for i in range(0,ntri):
        coord_vertices=triangle_coordinates_vertices(xyz_low_v,i)
        coord_circcenter=triangle_coordinate_circumcenter(xyz_low_c,i)
        local_coords_tri=triangle_local_coordinates(local_coords,i)
        res_x,res_y=convert_one_triangle(coord_vertices,coord_vertices,coord_circcenter,local_coords_tri)
        #Save x and y instead of lat and lon
        y_all[i,:]=np.array(res_y)
        x_all[i,:]=np.array(res_x)
    et=time.time()
    print("One loop with time "+str((et-st)/ntri)+" s.")    
    #Save file with resulting x and y (xyz_high 0 and 1)
    save_xy_vertices(x_all,y_all,fn_out)



if __name__ == "__main__":
    #Path to triangle list:
    fn_triangles=pg.triind_file
    #Path to high-resolution grid:
    fn_grid_high=pg.fn_grid_high
    #Path to low-resolution grid:
    fn_grid_low=pg.fn_grid_low
    
    #Transform coordinates of high-resolution grid
    #Path to the output file with the transformed coordinates:
    fn_out=pg.fn_coord_high
    prepare_tri_coordinates_projection(fn_triangles, fn_grid_high, fn_grid_low,fn_out)
    
    #Transform verticies of low-resolution grid
    #Path to the output file with the transformed vertices:
    fn_out=pg.fn_coord_low
    prepare_tri_coordinates_projection_lowres(fn_grid_low,fn_out)

