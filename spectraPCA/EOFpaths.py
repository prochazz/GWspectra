
import paths_general as pg

action_dir="/somepath/inter_wave_action_density_filled_log/" #Resulting N with nans filled with average
spr_dir   ="/somepath/3D_spr_old_group/" #3D spectra dir
dec_dir   ="/somepath/decomposition/" #Decomposition dir
regr_dir  ="/somepath/regroup/" #Directory with regrouped spectra
hint_dir  ="/somepath/regroup_H_interpolation/"#Horizontally interpolated spectra
vint_dir  ="/somepath/interp_wave_action_density_unim2/"#Wave action density interpolated also vertically
avsp_dir  ="/somepath/avrage/" #Average spectra of wave action density
pca_dir   ="/somepath/new_PCA_daily3_unim2/" #Resulting PCs
rec_dir   ="/somepath/PCA_reconstruct_daily3/" #From new_PCA_daily3

hor_dir=pg.horsp_dir #Horizontal spectra dir
avtri_dir=pg.av_dir #Averages on larger triangles

thick_path=pg.fn_alpha #Alpha coefficient between the spectra (file should contain at each line the name of a variable and the scaling factor)

grid_low=pg.fn_grid_low #Low resolution grid
