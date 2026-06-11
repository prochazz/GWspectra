from spectraPCA import EOFpaths
import paths_general as pg
import numpy as np
import xarray as xr
from mayavi import mlab

def plot3Dintersections(spfile,plotdir,groupnr):
    eigvecnr=0
    ds=xr.open_dataset(spfile)
    print("File opened.")

    average=ds.avrage.data
    average=np.transpose(average,(1,0,2))
    print(np.nanmax(np.absolute(average[...,0])))
    print(np.nanmax(np.absolute(average[...,-1])))
    average=average[...,:]#-np.log10(2)
    print(average.shape)
    k1d=ds.avrage.k.data*1000
    l1d=ds.avrage.l.data*1000
    m1d=ds.avrage.m.data[:]*1000 #Convert to kms
    print(np.nanmax(m1d))
    print(np.nanmax(ds.eigenvectors.m.data))
    extent=(0, 1, 0, 1, 0, 1) #How large will the plot be
    k,l,m= np.meshgrid(k1d, l1d, m1d, indexing='ij')
    fig=mlab.figure(bgcolor=(1,1,1), fgcolor=(0.,0.,0.), size=(600,600))
    fig.scene.parallel_projection = True
    array=average

    # Get global min and max for color scaling
    vmin = array.min()
    vmax = array.max()
    vmin=0
    vmax=5
    cont=mlab.contour3d(k,l,m,average, extent=extent,vmin=vmin,vmax=vmax,contours=11,colormap="viridis")
    mlab.outline(extent=extent)
    mlab.view(azimuth=45.0+180, elevation=45+15,distance=10)#Default+some change (distance selected to go further from object, in parallel doesnt do anything)
    mlab.move(right=-0.3) #To center the figure with the label
    fig.scene.camera.parallel_scale = 1.13
    print(mlab.view())
    cb=mlab.scalarbar(orientation='vertical',title=r"        $log(\tilde{N}+1)$",label_fmt='%.3f',nb_labels=5)
    try:
        scalar_bar = cb.scalar_bar
        scalar_bar.unconstrained_font_size = True
        scalar_bar.label_text_property.font_size = 24    # Tick labels (numbers)
        scalar_bar.title_text_property.font_size = 24    # Title
        scalar_bar.modified()
        print("New mayavi")
    except:
        # Fallback for older Mayavi versions - not used
        cb.label_text_property.font_size = 30
        cb.title_text_property.font_size = 30
        print("Old mayavi")
    
    mlab.draw()
    print("Figure figured.")
    fig.scene.render()
    mlab.draw()

    #Coordinates are boxes with size 1 around the data, zero with the negative corner
    mlab.text3d(1.0-0.1, -0.1, 0, "{:.2f}".format(round(np.nanmax(k1d),2)), scale=0.06, color=(0,0,0)) #upper x limit 
    mlab.text3d(0-0.1, -0.1, 0, "{:.2f}".format(round(np.nanmin(k1d),2)), scale=0.06, color=(0,0,0)) #Lower x limit
    mlab.text3d(0-0.15, 1, 0-0.1, "{:.2f}".format(round(np.nanmax(l1d),2)), scale=0.06, color=(0,0,0)) #Upper y limit
    mlab.text3d(0-0.3, 0.1, 0, "{:.2f}".format(round(np.nanmin(l1d),2)), scale=0.06, color=(0,0,0)) #Lower y limit
    mlab.text3d(0-0.2, 1+0.15, 0, "{:.2f}".format(round(np.nanmin(m1d),2)), scale=0.06, color=(0,0,0)) #Lower z limit
    mlab.text3d(0-0.2, 1+0.1, 1, "{:.2f}".format(round(np.nanmax(m1d),2)), scale=0.06, color=(0,0,0)) #Upper z limit
    mlab.text3d(0.5-0.2, -0.1, 0, 'k [rad/km]', scale=0.06, color=(0,0,0)) #X label 
    mlab.text3d(-0.5+0.1, 0.5+0.1, 0, 'l [rad/km]', scale=0.06, color=(0,0,0)) #Y label 
    mlab.text3d(0, 1+0.1, 0.1, 'm [rad/km]', scale=0.06, color=(0,0,0), orientation=[0,0,90],orient_to_camera=True) #z label 


    s = mlab.gcf().scene  # Get current scene (or mayavi.engine.current_scene)
    fig.scene.render()  
    mlab.draw()               # Final scene stabilization
    s.save(plotdir+'contour3d-group-'+str(groupnr)+'-fixax-samem2.png', size=(600, 600))  # Save as PNG with custom size
    mlab.close()

def plot3Dcontours_PCA(spfile,plotdir,groupnr):
    eigvecnr=2
    ds=xr.open_dataset(spfile)
    print("File opened.")
    eigvec=ds.eigenvectors.data[eigvecnr,...]
    eigvec=np.transpose(eigvec,(1,0,2))
    k1d=ds.eigenvectors.k.data*1000
    l1d=ds.eigenvectors.l.data*1000
    m1d=ds.eigenvectors.m.data*1000 #Convert to kms
    print(k1d.shape)
    print(l1d.shape)
    print(m1d.shape)
    extent=(0, 1, 0, 1, 0, 1) #How large will the plot be
    k,l,m= np.meshgrid(k1d, l1d, m1d, indexing='ij')
    fig=mlab.figure(bgcolor=(1,1,1), fgcolor=(0.,0.,0.), size=(600,600))
    fig.scene.parallel_projection = True
    array=eigvec
    # Get global min and max for color scaling
    cont=mlab.contour3d(k,l,m,array, extent=extent,contours=7,colormap="viridis")
    mlab.outline(extent=extent)
    mlab.view(azimuth=45.0+180, elevation=45+15,distance=4)#Default+some change (distance selected to go further from object)
    mlab.move(right=-0.3) #To center the figure with the label
    fig.scene.camera.parallel_scale = 1.13
    print(mlab.view())
    cb=mlab.colorbar(orientation='vertical',title="PC "+str(eigvecnr),label_fmt='%.3f')
    try:
        scalar_bar = cb.scalar_bar
        scalar_bar.unconstrained_font_size = True
        scalar_bar.label_text_property.font_size = 24    # Tick labels (numbers)
        scalar_bar.title_text_property.font_size = 24    # Title
        scalar_bar.modified()
    except:
        # Fallback for older Mayavi versions
        cb.label_text_property.font_size = 30
        cb.title_text_property.font_size = 30
    fig.scene.render()
    mlab.draw()
    #Coordinates are boxes with size 1 around the data, zero with the negative corner
    mlab.text3d(1.0-0.1, -0.1, 0, "{:.2f}".format(round(np.nanmax(k1d),2)), scale=0.06, color=(0,0,0)) #upper x limit 
    mlab.text3d(0-0.1, -0.1, 0, "{:.2f}".format(round(np.nanmin(k1d),2)), scale=0.06, color=(0,0,0)) #Lower x limit
    mlab.text3d(0-0.15, 1, 0-0.1, "{:.2f}".format(round(np.nanmax(l1d),2)), scale=0.06, color=(0,0,0)) #Upper y limit
    mlab.text3d(0-0.3, 0.1, 0, "{:.2f}".format(round(np.nanmin(l1d),2)), scale=0.06, color=(0,0,0)) #Lower y limit
    mlab.text3d(0-0.2, 1+0.15, 0, "{:.2f}".format(round(np.nanmin(m1d),2)), scale=0.06, color=(0,0,0)) #Lower z limit
    mlab.text3d(0-0.2, 1+0.1, 1, "{:.2f}".format(round(np.nanmax(m1d),2)), scale=0.06, color=(0,0,0)) #Upper z limit
    mlab.text3d(0.5-0.2, -0.1, 0, 'k [rad/km]', scale=0.06, color=(0,0,0)) #X label 
    mlab.text3d(-0.5+0.1, 0.5+0.1, 0, 'l [rad/km]', scale=0.06, color=(0,0,0)) #Y label 
    mlab.text3d(0, 1+0.1, 0.1, 'm [rad/km]', scale=0.06, color=(0,0,0), orientation=[0,0,90],orient_to_camera=True) #z label 

    print("Figure figured.")
    # Save the scene to a PNG file
    s = mlab.gcf().scene  # Get current scene (or mayavi.engine.current_scene)
    s.render()
    mlab.draw()
    s.save(plotdir+'contour3d-eigv-'+str(eigvecnr)+'-group-'+str(groupnr)+'-fixax-samem2.png', size=(600, 600))  # Save as PNG with custom size
    mlab.close()

def plot3Dreconstruction_PCA(spfile,plotdir,groupnr,nmax):
    eigvecmax=nmax
    ds=xr.open_dataset(spfile)
    print("File opened.")
    average=ds.avrage.data
    average=np.transpose(average,(1,0,2))
    print(average.shape)
    k1d=ds.avrage.k.data*1000
    l1d=ds.avrage.l.data*1000
    m1d=ds.avrage.m.data*1000 #Convert to kms
    print(k1d.shape)
    print(l1d.shape)
    print(m1d.shape)
    extent=(0, 1, 0, 1, 0, 1) #How large will the plot be
    k,l,m= np.meshgrid(k1d, l1d, m1d, indexing='ij')
    fig=mlab.figure(bgcolor=(1,1,1), fgcolor=(0.,0.,0.), size=(600,600))
    fig.scene.parallel_projection = True
    array=average

    # Get global min and max for color scaling
    vmin = array.min()
    vmax = array.max()
    print(vmin)
    print(vmax)
    cont=mlab.contour3d(k,l,m,average, extent=extent,vmin=0,vmax=5,contours=7,colormap="viridis")
    mlab.outline(extent=extent)
    mlab.view(azimuth=45.0+180, elevation=45+15,distance=4)#Default+some change (distance selected to go further from object)
    mlab.move(right=-0.3) #To center the figure with the label
    fig.scene.camera.parallel_scale = 1.13
    print(mlab.view())
    cb=mlab.colorbar(orientation='vertical',title=r"           $log(\tilde{N}_{"+str(eigvecmax)+"}+1)$",label_fmt='%.3f')
    try:
        scalar_bar = cb.scalar_bar
        scalar_bar.unconstrained_font_size = True
        scalar_bar.label_text_property.font_size = 24    # Tick labels (numbers)
        scalar_bar.title_text_property.font_size = 24    # Title
        scalar_bar.modified()
    except:
        # Fallback for older Mayavi versions
        cb.label_text_property.font_size = 24
        cb.title_text_property.font_size = 24


    fig.scene.render()
    mlab.draw()
    #Coordinates are boxes with size 1 around the data, zero with the negative corner
    mlab.text3d(1.0-0.1, -0.1, 0, "{:.2f}".format(round(np.nanmax(k1d),2)), scale=0.06, color=(0,0,0)) #upper x limit 
    mlab.text3d(0-0.1, -0.1, 0, "{:.2f}".format(round(np.nanmin(k1d),2)), scale=0.06, color=(0,0,0)) #Lower x limit
    mlab.text3d(0-0.15, 1, 0-0.1, "{:.2f}".format(round(np.nanmax(l1d),2)), scale=0.06, color=(0,0,0)) #Upper y limit
    mlab.text3d(0-0.3, 0.1, 0, "{:.2f}".format(round(np.nanmin(l1d),2)), scale=0.06, color=(0,0,0)) #Lower y limit
    mlab.text3d(0-0.2, 1+0.15, 0, "{:.2f}".format(round(np.nanmin(m1d),2)), scale=0.06, color=(0,0,0)) #Lower z limit
    mlab.text3d(0-0.2, 1+0.1, 1, "{:.2f}".format(round(np.nanmax(m1d),2)), scale=0.06, color=(0,0,0)) #Upper z limit
    mlab.text3d(0.5-0.2, -0.1, 0, 'k [rad/km]', scale=0.06, color=(0,0,0)) #X label 
    mlab.text3d(-0.5+0.1, 0.5+0.1, 0, 'l [rad/km]', scale=0.06, color=(0,0,0)) #Y label 
    mlab.text3d(0, 1+0.1, 0.1, 'm [rad/km]', scale=0.06, color=(0,0,0), orientation=[0,0,90],orient_to_camera=True) #z label 

    print("Figure figured.")
    # Save the scene to a PNG file
    s = mlab.gcf().scene  # Get current scene (or mayavi.engine.current_scene)
    s.render()
    mlab.draw()
    s.save(plotdir+'reconstr3d-zero-'+str(eigvecmax)+'-group-'+str(groupnr)+'-fixax2-samem2.png', size=(600, 600))  # Save as PNG with custom size
    mlab.close()

def plot3Doriginal_PCA(spfile,plotdir,groupnr):
    ds=xr.open_dataset(spfile)
    print("File opened.")

    average=np.log10(ds.data.data[0,0,...]+1)
    average=np.transpose(average,(1,0,2))
    average=average
    print(average.shape)
    k1d=ds.k.data*1000
    l1d=ds.l.data*1000
    m1d=ds.m.data*1000 #Convert to kms
    print(k1d.shape)
    print(l1d.shape)
    print(m1d.shape)
    print(ds.data.k.data)
    print(ds.data.l.data)
    print(ds.data.m.data)
    extent=(0, 1, 0, 1, 0, 1) #How large will the plot be
    k,l,m= np.meshgrid(k1d, l1d, m1d, indexing='ij')

    fig=mlab.figure(bgcolor=(1,1,1), fgcolor=(0.,0.,0.), size=(600,600))
    fig.scene.parallel_projection = True
    array=average

    vmin=0
    vmax=5
    cont=mlab.contour3d(k,l,m,average, extent=extent,vmin=vmin,vmax=vmax,contours=7,colormap="viridis")
    mlab.outline(extent=extent)
    mlab.view(azimuth=45.0+180, elevation=45+15,distance=4)#Default+some change (distance selected to go further from object)
    mlab.move(right=-0.3) #To center the figure with the label
    fig.scene.camera.parallel_scale = 1.13
    print(mlab.view())
    cb=mlab.colorbar(orientation='vertical',title=r"        $log(\tilde{N}+1)$",label_fmt='%.3f')
    try:
        scalar_bar = cb.scalar_bar
        scalar_bar.unconstrained_font_size = True
        scalar_bar.label_text_property.font_size = 24    # Tick labels (numbers)
        scalar_bar.title_text_property.font_size = 24    # Title
        scalar_bar.modified()
    except:
        # Fallback for older Mayavi versions
        cb.label_text_property.font_size = 24
        cb.title_text_property.font_size = 24
    
    fig.scene.render()
    mlab.draw()
    print(k1d)
    #Coordinates are boxes with size 1 around the data, zero with the negative corner
    mlab.text3d(1.0-0.1, -0.1, 0, "{:.2f}".format(round(np.nanmax(k1d),2)), scale=0.06, color=(0,0,0)) #upper x limit 
    mlab.text3d(0-0.1, -0.1, 0, "{:.2f}".format(round(np.nanmin(k1d),2)), scale=0.06, color=(0,0,0)) #Lower x limit
    mlab.text3d(0-0.15, 1, 0-0.1, "{:.2f}".format(round(np.nanmax(l1d),2)), scale=0.06, color=(0,0,0)) #Upper y limit
    mlab.text3d(0-0.3, 0.1, 0, "{:.2f}".format(round(np.nanmin(l1d),2)), scale=0.06, color=(0,0,0)) #Lower y limit
    mlab.text3d(0-0.2, 1+0.15, 0, "{:.2f}".format(round(np.nanmin(m1d),2)), scale=0.06, color=(0,0,0)) #Lower z limit
    mlab.text3d(0-0.2, 1+0.1, 1, "{:.2f}".format(round(np.nanmax(m1d),2)), scale=0.06, color=(0,0,0)) #Upper z limit
    mlab.text3d(0.5-0.2, -0.1, 0, 'k [rad/km]', scale=0.06, color=(0,0,0)) #X label 
    mlab.text3d(-0.5+0.1, 0.5+0.1, 0, 'l [rad/km]', scale=0.06, color=(0,0,0)) #Y label 
    mlab.text3d(0, 1+0.1, 0.1, 'm [rad/km]', scale=0.06, color=(0,0,0), orientation=[0,0,90],orient_to_camera=True) #z label 

    print("Figure figured.")
    # Save the scene to a PNG file
    s = mlab.gcf().scene  # Get current scene (or mayavi.engine.current_scene)
    s.render() 
    mlab.draw() 
    s.save(plotdir+'total3d-zero-group-'+str(groupnr)+'-fixax2-unim2.png', size=(600, 600))  # Save as PNG with custom size
    mlab.close()

if __name__ == "__main__":
    print("Started")
    nmax=200 #For reconstruction plot
    plotdir=pg.plot_dir+"pca/daily3/"
    for i in range(10):
        spfile=EOFpaths.pca_dir+"pca_new_eigen_group_"+str(i)+".nc"
        spfile_lim=EOFpaths.rec_dir+"zero-reconstruction-window-group-" + str(i)  +"-max-"+str(nmax)+".nc"
        orfile=EOFpaths.vint_dir+"interp-alt0-fileslide_0-regroup-"+str(i)+".nc"
        plot3Dintersections(spfile,plotdir,i) #Average wave action density
        plot3Dcontours_PCA(spfile,plotdir,i) #First principal components - number of the component should be chosen inside
        plot3Dreconstruction_PCA(spfile_lim,plotdir,i,nmax) #Reconstruction of the spectrum 
        plot3Doriginal_PCA(orfile,plotdir,i)#Original spectrum that is reconstructed 
        