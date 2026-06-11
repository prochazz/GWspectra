import netCDF4 as nc
from horizontal_spectra import buoyancy

#This is a modified version of the code available as
#Chew, R. (2026). pyCSA (1.0.0). Zenodo. https://doi.org/10.5281/zenodo.20634759

class ncdata(object):

    def __init__(self, read_merit = False, padding = 0, padding_tol = 50):
        self.read_merit = read_merit
        self.padding = padding_tol + padding

    def read_dat(self, fn, obj):
        df = nc.Dataset(fn)

        for key, _ in vars(obj).items():
            if key in df.variables:
                setattr( obj, key, df.variables[key][:] )

        df.close()

    def read_var(self,fn,obj):
        df=nc.Dataset(fn)
        varlist=['u','v','w','temp','pres','var']
        for key in varlist:
            if key in df.variables:  
                setattr(obj,"var",df.variables[key][:,:,...])  
        if not(df['time'].calendar=="proleptic_gregorian"):
            print("Calendar not proleptic gregorian.")
        setattr(obj,"time",df['time'][:])
        df.close()

    def read_buoyancy(self,fnt,obj,trilist,trilen):
        df_p=nc.Dataset(fnt[0])
        df_T=nc.Dataset(fnt[1])
        p=df_p.variables['pres'][:,:,:].data
        T=df_T.variables['temp'][:,:,:].data
        #b=buoyancy.compute_buoyancy(p,T,trilist,trilen)
        b=buoyancy.compute_buoyancy_global(p,T)
        setattr(obj,"var",b) 
        setattr(obj,"time",df_p['time'][:])

    def read_clonclat(self,fn,obj):
        df=nc.Dataset(fn)    
        setattr(obj,"clon",df.variables['clon'][:].data)
        setattr(obj,"clat",df.variables['clat'][:].data)
        df.close()

    def read_coordsxy(self,fn,obj):
        df=nc.Dataset(fn)    
        setattr(obj,"coord_x",df.variables['coord_x'][:].data)
        setattr(obj,"coord_y",df.variables['coord_y'][:].data)
        df.close()    

    def load_dat(self,lat,lon,obj):
        setattr(obj,"clat",lat)
        setattr(obj,'clon',lon)
    
    def load_coord(self,x,y,obj):
        setattr(obj,"coord_x",x)
        setattr(obj,'coord_y',y)

    def load_var(self,var,varname,obj):
        setattr(obj,"var",var)
        setattr(obj,"varname",varname)
