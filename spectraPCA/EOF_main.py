from spectraPCA import EOFpaths
import multiprocessing as mp
from pathlib import Path
import gc
import os
from spectraPCA.timespectrum2 import run_all_variables_parallel
from spectraPCA.regroup_for_PCA import regroup
from spectraPCA.interp_kl import interpolate_kl
from spectraPCA.decomposition2 import decompose
from spectraPCA.saveinterp import compute_avrgae_save
from spectraPCA.m_interp import vertical_interp



def main():
    variables = ["u", "v", "w", "p", "b"]
    # Process each file_slide
    #Each of our files contains 2 hours. To get daily spectra, we take fileslides 0, 12, 24,..., i.e. with shift of 24 hours.
    for fileslide in [0, 12, 24, 36, 48, 60, 72]: #Group of three doable in 8 hour
        print(f"\n{'='*60}")
        print(f"Processing file_slide {fileslide}")
        print(f"{'='*60}")
        print("\n[STEP 1/2] Computing 3D spectra...")
        run_all_variables_parallel(file_slide=fileslide)
        
        #Step 2: Regroup files for all variables IN PARALLEL
        print("\n[STEP 2/2] Regrouping files in parallel...") 
        with mp.Pool(processes=2) as pool:  # 5 processes for 5 variables, decreased for efficiency on less resources
            pool.map(regroup, variables)
        

        print("deleting old groups")
        for var in variables:
            directory = Path(EOFpaths.spr_dir + var + "/")
            for file in directory.iterdir():
                if file.is_file():
                    file.unlink()  # unlink() deletes the file
                    print(f"Deleted: {file.name}")


        for groupid in range(3, 4):
            finalfile=EOFpaths.avsp_dir+"avarage-action-window-file-slide_" + str(fileslide) + "-group-" + str(groupid)  + ".nc"
            if os.path.exists(finalfile):
                print("Skipping group "+str(groupid)+" for slide "+str(fileslide))
                continue
            for var in variables:
                print(f"horizental interpolation of variable {var}")
                interpolate_kl(groupid, var)
            
            decompose(groupnr=groupid, file_slide=fileslide)

            vertical_interp(group_id=groupid, file_slide=fileslide)

            directory = Path(EOFpaths.dec_dir)
            for file in directory.iterdir():
                if file.is_file():
                    file.unlink()  # unlink() deletes the file
                    print(f"Deleted: {file.name}")
        
            compute_avrgae_save(groupnr=groupid, file_slide=fileslide)
        
        for var in variables:
            directory = Path(EOFpaths.regr_dir + var + "/")
            for file in directory.iterdir():
                if file.is_file():
                    file.unlink()  # unlink() deletes the file
                    print(f"Deleted: {file.name}")
        gc.collect()
if __name__ == "__main__":
   main()