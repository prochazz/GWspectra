import time
import numpy as np
import multiprocessing as mp
from functools import partial
import math
from gc import collect
import os
import horizontal_spectra.subsetdatafunctions_d as dysub
import horizontal_spectra.testplotfunctions_d as dyplot
import horizontal_spectra.transformations_d as dytran
import horizontal_spectra.savefunctions_d as dysav
from horizontal_spectra.src import io, var, fourier,lin_reg
import paths_general as pg



def mainfunction():
    varnames=["u","v","w","b","pres"]#Can be e.g. only ["u"] to get one variable only
    for var in varnames:
        runcomputation_var(var)
        print("Variable ",var," finished")

def round_toeven(n):
    answer = round(n)
    if not answer%2:
        return answer
    if abs(answer+1-n) < abs(answer-1-n):
        return answer + 1
    else:
        return answer - 1

def result_nhij(n_low,k_low,dx,mult_ny,preselect_nhij):
    if preselect_nhij:
        a_low=5050/n_low/2**k_low #Effective distance of points in the grid
        more=1.5
        nhi=a_low/dx/2*more/mult_ny
        nhj=a_low*math.sqrt(3)/2/dx*more/mult_ny
        nhi=round_toeven(nhi)#make it even
        nhj=round_toeven(nhj)
    else:
        nhi=-1
        nhj=-1
    return nhi,nhj

def init_mp(high_y,high_x,low_y,low_x,icondata_var,tri_list,tri_len):
    # A global dictionary storing the variables passed from multiprocessing initializer.
    if not 'var_dict' in globals():
        global var_dict
        var_dict = {}
        var_dict['high_y']    = high_y[0]
        var_dict['high_y_sh'] = high_y[1]
        var_dict['high_x']    = high_x[0]
        var_dict['high_x_sh'] = high_x[1]
        var_dict['low_y']    = low_y[0]
        var_dict['low_y_sh'] = low_y[1]
        var_dict['low_x']    = low_x[0]
        var_dict['low_x_sh'] = low_x[1]
        var_dict['icondata_var']    = icondata_var[0]
        var_dict['icondata_var_sh'] = icondata_var[1]
        var_dict['tri_list']    = tri_list[0]
        var_dict['tri_list_sh'] = tri_list[1]
        var_dict['tri_len']    = tri_len[0]
        var_dict['tri_len_sh'] = tri_len[1]
    #print("Multiprocessing initialised.")

def plots_after_computation(ktr_phys,ltr_phys,freqs_list,mult_ny,transform,varname,plot_dir):
    #Plotting
    freqs=freqs_list[0]
    if transform:
        dyplot.plots_after_computation(ktr_phys,ltr_phys,freqs,mult_ny,transform,varname,plot_dir,"")
    else:
        dyplot.plots_after_computation(ktr_phys,ltr_phys,freqs,mult_ny,transform,varname,plot_dir,"")

def createctypearrs(varlist):
    result=[]
    for var in varlist:
        X_shape=var.shape
        X = mp.RawArray('d', var.size)
        X_np = np.frombuffer(X, dtype=np.float64).reshape(X_shape)
        np.copyto(X_np, var)
        result.append([X,X_shape])
    return result

def createctypearrs_float32(varlist):
    result=[]
    for var in varlist:
        X_shape=var.shape
        X = mp.RawArray('f', var.size)
        X_np = np.frombuffer(X, dtype=np.float32).reshape(X_shape)
        np.copyto(X_np, var)
        result.append([X,X_shape])
    return result

def createctypearrs_int(varlist):
    #Copy variables from varlist to new arrays that can be shared among multiprocessing processes
    result=[]
    for var in varlist:
        X_shape=var.shape
        X = mp.RawArray('i', var.size)
        X_np = np.frombuffer(X, dtype=np.int32).reshape(X_shape)
        np.copyto(X_np, var)
        result.append([X,X_shape])
    return result


def horizontalfourier_one(varname,grid_high,icondata,vert_x,vert_y,n,k,testplots,reconstruction,transform,mult_ny,lam,plot_dir,nhi,nhj,dx):
    #FOURIER FITTING ON THE WHOLE DOMAIN (I have irregulary spaced data)    

    if testplots:
        dyplot.plot_2D_contourf(grid_high.coord_x,grid_high.coord_y,icondata.var,plot_dir,"original-m.pdf") 

    #Transform the axes so that the data are approximately equidistant (assumes ICON grid with data at centre of the triangles)
    if transform:
        x1,y1,x2,y2=dytran.find_axis_directions(grid_high.coord_x,grid_high.coord_y)
        coord_x2,coord_y2=dytran.transform_axis(grid_high.coord_x,grid_high.coord_y,x1,y1,x2,y2)
    else:
        coord_y2=grid_high.coord_y
        coord_x2=grid_high.coord_x    
    if testplots:
        if transform:
            dyplot.plot_2D_with_lines(grid_high,icondata,x1,x2,y1,y2,plot_dir,"2Dwithlines.png")
            dyplot.plot_transformed_points(coord_x2,coord_y2,plot_dir,"2Dtransformed.png")
        else:
            dyplot.plot_transformed_points(grid_high.coord_x,grid_high.coord_y,plot_dir,"2Dpoints.pdf")

    #Tapering:

    ##Detrend the transformed field
    plan=dytran.interpolateplane_gpt(grid_high,icondata)
    icondata.var=icondata.var-plan
    if testplots:
        dyplot.plot_2D_contourf(grid_high.coord_x,grid_high.coord_y,icondata.var,plot_dir,"beforetaper.pdf")
    icondata.var=dytran.taper_tukey_tri(icondata.var,grid_high.coord_x,grid_high.coord_y,vert_x,vert_y,0.2)
    #print("Size of data with the taper is ",np.sum(icondata.var**2))
    grid_high.coord_y=coord_y2
    grid_high.coord_x=coord_x2
    if testplots:
        dyplot.plot_2D_contourf(grid_high.coord_x,grid_high.coord_y,icondata.var,plot_dir,"deplaned.pdf")
    
    #I want the whole field
    icondata.topo_m = icondata.var
    icondata.lat_m=grid_high.coord_y
    icondata.lon_m=grid_high.coord_x

    #Get optimal number of coefficients
    
    latext=np.abs(np.amax(icondata.lat_m)-np.amin(icondata.lat_m))
    lonext=np.abs(np.amax(icondata.lon_m)-np.amin(icondata.lon_m))
    earth_rad=6373
    if transform:
        dx=(earth_rad/(n*pow(2,k)*math.sin(2*math.pi/5))) #Formula for dx in the transformed coordinates
    
    #print("dx is "+str(dx))
    if nhi==-1:
        nhi=lonext/dx/2/(mult_ny) #Division by two, because the variable stands only for the positive values
        nhi=round_toeven(nhi)
    if nhj==-1:    
        nhj=latext/dx/(mult_ny)
        nhj=round_toeven(nhj)

    #pf0=time.time()
    fobj = fourier.f_trans(nhi, nhj,dx=dx)
    fobj.do_full(icondata)
    #pf1=time.time()
    #print("precalculation of fourier coefficients took "+ str(pf1-pf0)+" s")        
    lin_reg.do_inversion(fobj,icondata,lam)
    sh=icondata.var.shape

    am_l,data_recons_l=[],[]
    #timeav=0
    for timestep in range(0,sh[0]):
        for level in range(0,sh[1]):
            icondata.topo_m=icondata.var[timestep,level,:]
            if reconstruction:
                am, data_recons=lin_reg.do_solve(fobj,icondata,reconstruction)
                am_l.append(am); data_recons_l.append(data_recons)
            else:
                am,time1=lin_reg.do_solve(fobj,icondata,reconstruction)
                #timeav=timeav+time1
                am_l.append(am)
    #timeav=timeav/(sh[0]*sh[1])
    #print("solving another level/time took in average "+ str(timeav)+" s")        
    am=np.reshape(np.array(am_l).flatten(),(sh[0],sh[1],am.shape[0]))
    if reconstruction:
         data_recons=np.reshape(np.array(data_recons_l).flatten(),(sh[0],sh[1],data_recons.shape[0]))
    assert (am[0,0,:]==am_l[0]).all(), print("Wrong transformation from list to array")

    ####################################################
    #Transform back and get frequencies
    
    #pt0=time.time()
    if transform:
        coord_x2,coord_y2=dytran.transform_axis_back(grid_high.coord_x,grid_high.coord_y,x1,y1,x2,y2)
    else:
        coord_x2,coord_y2=grid_high.coord_x,grid_high.coord_y
    icondata.lon,icondata.lat=coord_x2,coord_y2
    grid_high.coord_x,grid_high.coord_y=coord_x2,coord_y2

    all_mj,all_mi,all_ampl=fobj.fill_all_frequencies(am)
    #print("Size of the spectrum with the taper is ",np.sum(np.absolute(all_ampl)**2)*len(all_mj)*len(all_mi)*16)
    freqs = all_ampl
    freqs_list=[freqs]
    if reconstruction:
        data_recons=data_recons+plan
        data_recons_list=[data_recons]

    if testplots:
        if reconstruction:
            dyplot.plot_field_reconstruction(plot_dir,"original.png","reconstructednho"+varname+".png", icondata.lat,icondata.lon,icondata.var+plan,  data_recons)

    kk,ll=np.meshgrid(all_mi,all_mj)
    kflat,lflat=kk.flatten(),ll.flatten()

    #Convert first to physical wavenumbers (expressing number of waves per region), than transform back:
    #Is (maybe) approximate: lonext and latext need to be chosen differently?
    if transform:
        ktr_phys,ltr_phys=dytran.transform_axis_back(2*math.pi*kflat/lonext,2*math.pi*lflat/latext,x1,x2,y1,y2) #For k and l different transformation!    
        ktr_phys=np.array(ktr_phys,dtype=np.float32)
        ltr_phys=np.array(ltr_phys,dtype=np.float32)
    else:
        ktr_phys1D,ltr_phys1D=np.array(2*math.pi*all_mi/lonext,dtype=np.float32),np.array(2*math.pi*all_mj/latext,dtype=np.float32)
    
    #pt2=time.time()
    #print("Processing after the inversion took "+ str(pt2-pt0)+" s")        

    if transform:
        return ktr_phys,ltr_phys,freqs_list#,data_recons_list
    else:
        return ktr_phys1D,ltr_phys1D,freqs_list#,data_recons_list
    ########################################################
    

def process_one_triangle(plot_dir, n, k, testplots, reconstruction, transform, mult_ny, lam, varname, reader, dx, nhi, nhj,  tri_i):
    #ktr_s,ltr_s,freqs_s,tri_s=out_s
    #Reshape needed global variables
    grid_low=var.grid()
    grid_low.coord_y = np.frombuffer(var_dict['low_y'], dtype=np.float64).reshape(var_dict['low_y_sh'] )
    grid_low.coord_x = np.frombuffer(var_dict['low_x'], dtype=np.float64).reshape(var_dict['low_x_sh'] )
    grid_high=var.grid()
    grid_high.coord_y = np.frombuffer(var_dict['high_y'], dtype=np.float64).reshape(var_dict['high_y_sh'] )
    grid_high.coord_x = np.frombuffer(var_dict['high_x'], dtype=np.float64).reshape(var_dict['high_x_sh'] )
    icondata=var.icondata_cell(varname=varname)
    icondata.var=np.frombuffer(var_dict['icondata_var'], dtype=np.float32).reshape(var_dict['icondata_var_sh'] )
    trilist = np.frombuffer(var_dict['tri_list'], dtype=np.int32).reshape(var_dict['tri_list_sh'] )
    trilen = np.frombuffer(var_dict['tri_len'], dtype=np.int32).reshape(var_dict['tri_len_sh'] )

    data_res, x_res, y_res =dysub.subset_triangle_trilist_xy(grid_high,icondata,trilist,trilen,tri_i)

    del grid_high,icondata
    collect()
    grid_small = var.grid()
    data_small = var.icondata_cell(varname=varname)
    reader.load_coord(x_res,y_res,grid_small)
    del y_res,x_res
    reader.load_var(data_res,varname,data_small)
    del data_res
    collect()
    vert_x,vert_y=grid_low.coord_x[tri_i,:],grid_low.coord_y[tri_i,:]
      
    ktr_phys,ltr_phys,freqs_list=horizontalfourier_one(varname,grid_small,data_small,vert_x,vert_y,n,k,testplots,reconstruction,transform,mult_ny,lam,plot_dir,nhi,nhj,dx)
    if testplots: plots_after_computation(ktr_phys,ltr_phys,freqs_list,mult_ny,transform,varname,plot_dir)
    return ktr_phys, ltr_phys, freqs_list[0], tri_i


def process_triangle_group(save_dir,plot_dir, n, k, testplots, reconstruction, transform, mult_ny, lam, varname, reader, dx, nhi, nhj, timestr,timear,alt, ranges,group_i):
    path=save_dir+dysub.varname_filename(varname)+"/horsp-"+dysub.varname_filename(varname)+"-ny"+str(mult_ny)+"_group-"+str(group_i)+"_"+timestr+".nc"
    #if os.path.exists(path):
    #    print("File ",path," already done, continuing.")
    #    return
    ktr=[]
    ltr=[]
    freq=[]
    trigroup=ranges[group_i]
    for tri_i in trigroup:# (4733,4734) and (105,106) for plotting of triangles shown in the manuscript
        ktr1, ltr1, freq1, tri1=process_one_triangle(plot_dir, n, k, testplots, reconstruction, transform, mult_ny, lam, varname, reader, dx, nhi, nhj,  tri_i)
        ktr.append(ktr1); ltr.append(ltr1); freq.append(freq1)
    dysav.savefunction_4D_diffshapes(ktr,ltr,freq,trigroup,varname,timear,alt,path)


def runcomputation_var(varname):
    #Computes horizontal spectra for a given variable

    #File with the data:
    data_dir=pg.data_dir
    #Directory for test plots:
    plot_dir=pg.plot_dir+"horizontal-tests/"
    if not os.path.exists(plot_dir): 
        os.mkdir(plot_dir)
    #Directory to save the file with spectra
    save_dir=pg.horsp_dir
    #Adress to the list of triangle indices:
    fn_tri=pg.triind_file
    #Parameters of the high-resolution RnBk grid:
    n=pg.n_high
    k=pg.k_high
    #Parameters of the low-resolution RnBk grid:
    n_low=pg.n_low
    k_low=pg.k_low
    preselect_nhij=False #Decide if nhi and nhj should be the same for all grids #TRUE LEEDS TO QUESTIONABLE INTERPRETATION OF K AND L
    testplots=False #If testplots during the computation should be done
    transform=False #Decide if the points should be first transformed to equidistant grid; switch not tested in newest code versions
    reconstruction=False #Choose if reconstruction of the original field from the Fourier coefficients should be computed; switch not tested in newest code versions
    mult_ny=4 #Multiple of nyquist frequency up to which should be computed
    lam=1e-1 #Normalisation of Fourier fitting factor
    nrproc=128#Number of processes of the multiprocessing pool, can be decreased based on computational capacities
    nonefile=128 #Number of triangles to be saved to one file
    fn_coord_high=pg.fn_coord_high
    fn_coord_low=pg.fn_coord_low
    #Name of variable inside the file (longer variant): u, v, w, pres, b
    if varname=="b":
        fili_p=dysub.listfiles(data_dir,"pres")
        fili_T=dysub.listfiles(data_dir,"temp")
        fili=list(zip(fili_p, fili_T))
    else:
        fili=dysub.listfiles(data_dir,varname)
    
    for fil in fili: #Can be taken a subset to take only a few timesteps
        if type(fil) is tuple:
            fn_data_high=tuple([data_dir+fli for fli in list(fil)])
            timestr=fn_data_high[0].split("_")[-1][:-3]
        else:
            fn_data_high=data_dir+fil
            timestr=fn_data_high.split("_")[-1][:-3]
        alt=np.array(pg.alts)#[:1] #altitudes in the data file, specific level can be selected
        # initialise data objects
        grid_low = var.grid()
        grid_high = var.grid()
        icondata = var.icondata_cell(varname=varname)
        reader = io.ncdata()

        dx=5050/n/2**k # = approx 2.5 km for R2B10, formula for approximate mesh size in km
        nhi,nhj=result_nhij(n_low,k_low,dx,mult_ny,preselect_nhij)

        #read information about triangles positions.
        tri_list=np.load(fn_tri,allow_pickle=True)
        tri_list2,tri_len=dysub.fillnovalues(tri_list)
        del tri_list
        collect()

        ntri=len(tri_len) #number of triangles in the low-resolution grid

        #Divide the range(0,ntri) to parts saved to individual files
        if ntri%nonefile == 0:
            ncycles=ntri//nonefile
        else:
            ncycles=int(math.ceil(ntri/nonefile))
        print("Ncycles is ",ncycles)
        ranges=np.split(np.arange(ntri),ncycles)

        ##Test if not all already done for this file
        #done=True
        #for i in range(0,ncycles):
        #    path=save_dir+varname+"/horsp-"+varname+"-ny"+str(mult_ny)+"_group-"+str(i)+"_"+timestr+".nc"
        #    if not os.path.exists(path):
        #        done=False
        #        break
        #if done==True:
        #    print("The timestep ", timestr, " already finished, moving to the next one.")
        #    continue

        # read variable (dimension allways time x height x ncells)
        print("Reading variable")
        if varname=="b":
            reader.read_buoyancy(fn_data_high,icondata,tri_list2,tri_len)
        else:
            reader.read_var(fn_data_high, icondata) 
            icondata.var=icondata.var.data
        timear=icondata.time.data

        # read grids
        print("Reading grids")
        reader.read_coordsxy(fn_coord_high,grid_high)
        reader.read_coordsxy(fn_coord_low,grid_low)

        print("After reading everything")  

        #Prepare vectors for parallelization
        triangle_proc_group=partial(process_triangle_group,save_dir,plot_dir, n, k, testplots, reconstruction, transform, mult_ny, lam, varname, reader, dx, nhi, nhj,timestr,timear,alt,ranges)
        print("Creating multiprocessing arrays")
        print(icondata.var.dtype)
        [icondata_var]=createctypearrs_float32([icondata.var])
        del icondata
        [low_x,low_y]=createctypearrs([grid_low.coord_x,grid_low.coord_y])
        del grid_low.coord_x,grid_low.coord_y
        [high_x,high_y]=createctypearrs([grid_high.coord_x,grid_high.coord_y])
        del grid_high
        [trilist_mp,trilen_mp]=createctypearrs_int([tri_list2,tri_len])
        del tri_list2,tri_len
        collect()

    
        pool=mp.Pool(nrproc,initializer=init_mp, initargs=(high_y,high_x,low_y,low_x,icondata_var,trilist_mp,trilen_mp))
        et2=time.time()
        cycles=np.arange(0,ncycles)
        pool.map(triangle_proc_group,cycles)
        et3=time.time()
        print("pooling took "+str(et3-et2)+" s")
        pool.close()
        pool.join()  



if __name__ == "__main__":
    mainfunction()