
#General paths
data_dir=     '/somepath/DYAMOND_winter_ten_minute_output/' #Path with the simulation
plot_dir=     "/somepath/images/" #General folder with images, individual parts of the code use different subfolders
av_dir=       "/somepath/data/averaged/" #Folder with averaged variables
horsp_dir=    "/somepath/data/horizontal-correction/" #Directory with horizontal spectra
timesp_dir=   "/somepath/data/sp3d-daily/" #Directory with temporal spectrum
gwsp_dir=     "/somepath/data/decomposed-correction/" #Directory with projected GW spectrum
triind_file=  "/somepath/data/averaged/triangles_list-sphere.npy" #List of triangle indices
fn_grid_low=  "/somepath/data/icon_grid_0012_R02B04_G.nc" #Horizontal grid file of low-resoltion simulation
fn_grid_high= '/somepath/DYAMOND_winter/icon_grid_R2B10.nc' #Vertical grid file of low-resolution simulation
fn_coord_high="/somepath/b381585/data/averaged/coordinates_projection.nc" #Projection of the coordinates of the high-resolution grid
fn_coord_low= "/somepath/data/averaged/projection-vertices.nc" #Projection of the vertices of the low-resolution grid
fn_alpha=     "/somepath/data/alphas/scales.txt" #Path to file with coefficients to rescale the horizontal spectra
dir_alpha=    "/somepath/data/alphas/" #Directory for files for computation of the scaling coefficient
fileplot_dir= "/somepath/data/forfigures/"#Additional plot for files needed for images
#Parameters of the high-resolution RnBk grid:
n_high=2
k_high=10
#Parameters of the low-resolution RnBk grid:
n_low=2
k_low=4

#Altitudes of the high-resolution data:
alts=[15113.594, 13021.524, 11021.524, 9021.524, 7021.524, 5033.731]
#File with level thickness:
fn_thick=av_dir+"thickness.txt"
#Dates of the simulation files:
dates=["20200123T000000Z","20200123T020000Z","20200123T040000Z","20200123T060000Z","20200123T080000Z","20200123T100000Z","20200123T120000Z",
           "20200123T140000Z","20200123T160000Z","20200123T180000Z","20200123T200000Z","20200123T220000Z"]
