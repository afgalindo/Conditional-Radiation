import numpy as np

class Mesh:
    def __init__(self,Number_of_Elements_x,Number_of_ghost_cells, Left_limit, Right_limit):
        self.Ng               = Number_of_ghost_cells # Number of ghost cells
        self.L                = Left_limit
        self.R                = Right_limit
        self.L_x              = self.R-self.L #Length of the physical space x interval 
        self.N_x              = Number_of_Elements_x # Number of elements in the physical space x
        self.dx               = ((self.R - self.L)/self.N_x) # dx is the size of the elements in the physical space x
        self.range_x          = np.arange(0,2*self.Ng+self.N_x)  #indexes of the physical space x
        self.range_internal_x = np.arange(self.Ng,self.N_x+self.Ng)# Contains the center points of the interior cells.
        self.x                = np.zeros((self.N_x+2*self.Ng)) # x_i array, contains the center points of the cells.
        self.construct_x() # construct the x_i array
        
    # construct the array x, contains the center points of the cells.
    def construct_x(self):
        self.x[0]=self.L-0.5*self.Ng*self.dx

        for i in range(1, 2*self.Ng+self.N_x):
            self.x[i] = self.x[i-1] + self.dx
