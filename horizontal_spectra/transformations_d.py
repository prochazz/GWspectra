import numpy as np
import math
from functools import partial
from scipy.optimize import minimize
import numba as nb

def find_axis_directions(x,y):
    # Input: x and y in km
    # Will find optimal axis directions in hexagonal grid
    i=0
    found=False
    #Find first guess of the optimal data step (could be chosen differently for nonquadrilateral grid)
    step=math.sqrt((np.amax(x)-np.amin(x))*(np.amax(y)-np.amin(y))/len(x))
    step=2.5 #Take for R2B10, in km
    while not found:
        #Select a central point
        i=i+1
        x0,y0=x[i],y[i]
        edge=False
        dist=0
        #Find three nearest triangle centers
        while not (found or edge):
            dist=dist+step
            mask=np.logical_and(np.abs(x-x0)<dist,np.abs(y-y0)<dist)
            number=np.sum(mask)
            if number==4:
                found=True
            elif number>4:
                dist=dist-step
                step=step/2
                print("Step too large, decreasing step")  
            elif (number>1) and (number<4):
                print("Selected point is on the edge")
                edge=True    
            elif number==1:
                step=step*1.5
                print("Step too small, repeating with larger")  
    mask[i]=False #I am not interested in the central point
    #Compute differences of two pairs
    px,py=x[mask],y[mask]
    x1,y1=px[1]-px[0],py[1]-py[0]
    x2,y2=px[0]-px[2],py[0]-py[2]
    norm1=math.sqrt(x1**2+y1**2)
    norm2=math.sqrt(x2**2+y2**2)
    #x2,y2=px[2]-px[0],py[2]-py[0]
    return x1/norm1,y1/norm1,x2/norm2,y2/norm2

def transform_axis(x,y,x1,y1,x2,y2):
    det=x1*y2-x2*y1
    assert not (det==0), "Axis directions the same"
    x_tilda=1/det*(y2*x-y*x2)
    y_tilda=1/det*(x1*y-x*y1)
    return x_tilda,y_tilda

def transform_axis_back(x_tilda,y_tilda,x1,y1,x2,y2):
    x=x1*x_tilda+x2*y_tilda
    y=y1*x_tilda+y2*y_tilda
    return x,y

def plane_gpt(x, y, params):
    a, b, c = params
    return a * x + b * y + c

def error_gpt(params, x, y, z):
    plane_z = plane_gpt(x, y, params)
    return np.sum((plane_z - z) ** 2)

def interpolateplane_2Dfield_gpt(grid, data2D):

    if not grid.clon==None:
        x, y, z = grid.clon, grid.clat, data2D
    else:
        x, y, z = grid.coord_x, grid.coord_y, data2D
    fun = partial(error_gpt, x=x[::2], y=y[::2], z=z[::2])
    params0 = [0, 0, 0]
    res = minimize(fun, params0,method="COBYLA") #Different method with better results
    return plane_gpt(x, y, res.x)

def interpolateplane_gpt(grid, icondata):
    sh = icondata.var.shape
    plan = np.empty(sh)
    for timestep in range(sh[0]):
        for level in range(sh[1]):
            a=np.average(icondata.var[timestep, level])
            plan[timestep, level] = interpolateplane_2Dfield_gpt(grid, icondata.var[timestep, level]-a)+a
    return plan

def window_tukey_1d(x,xmin,xmax,alpha):
    window=np.ones(np.shape(x))
    maskmin=np.where(x<=xmin+alpha*(xmax-xmin)/2)
    maskmax=np.where(x>=xmax-alpha*(xmax-xmin)/2)
    window[maskmin]=1/2*(1-np.cos(2*3.14159/alpha*(x[maskmin]-xmin)/(xmax-xmin)))
    window[maskmax]=1/2*(1-np.cos(2*3.14159/alpha*(x[maskmax]-xmin)/(xmax-xmin)))
    return window


def distance_line_points(x1,y1,x2,y2,x,y):
    s=math.sqrt((x1-x2)**2+(y1-y2)**2)
    c=np.abs((x2-x1)*(y1-y)-(x1-x)*(y2-y1))
    return c/s

def taper_tukey_tri(data,x,y,vort_x,vort_y,alpha):
    y1,y2,y3=vort_y[:]
    x1,x2,x3=vort_x[:]
    da=distance_line_points(x1,y1,x2,y2,x,y)
    awindow=window_tukey_1d(da,da.min(),da.max(),alpha)
    db=distance_line_points(x2,y2,x3,y3,x,y)
    bwindow=window_tukey_1d(db,db.min(),db.max(),alpha)
    dc=distance_line_points(x3,y3,x1,y1,x,y)
    cwindow=window_tukey_1d(dc,dc.min(),dc.max(),alpha)
    taper2D=awindow*bwindow*cwindow
    if data.ndim==2:
        return data*taper2D
    if data.ndim==3:
        return data*taper2D[None,...]
    return data*taper2D[None,None,...]