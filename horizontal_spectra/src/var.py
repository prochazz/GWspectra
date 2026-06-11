
class grid(object):
    def __init__(self):
        self.clat = None
        self.clat_vertices = None
        self.clon = None
        self.clon_vertices = None
        self.links = None

class icondata(object):
    def __init__(self):
        self.var=None
        self.analysis = None

class icondata_cell(icondata):
    def __init__(self,varname):
        super().__init__()
        self.varname=varname