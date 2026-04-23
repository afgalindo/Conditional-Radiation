import numpy as np
# Constructs a mesh of interior and cell values for a staggered Finite-Volume method.
# left_boundary: the left boundary of the domain
# right_boundary: the right boundary of the domain
# Nz: the number of interior cells
# Ng: the number of ghost cells on each side of the domain (it willl be 1)

class Mesh:
    def __init__(self, left_boundary, right_boundary, Nz, Ng):
        self.left_boundary      = left_boundary
        self.right_boundary     = right_boundary
        self.interval_length    = right_boundary-left_boundary
        self.Nz                 = Nz
        self.Ng                 = Ng
        self.dz                 = (self.right_boundary - self.left_boundary) / self.Nz
        self.idz_cell           = np.arange(0,self.Nz+2*self.Ng)
        self.idz_faces          = np.arange(0,self.Nz+1+2*self.Ng)
        self.idz_int_cell       = np.arange(self.Ng,self.Nz+self.Ng)# Contains the indeces  of the interior cells.
        self.idz_int_faces      = np.arange(self.Ng,self.Nz+self.Ng+1) # Contains the indeces of the faces.
        # Construct the interior and cell values for the mesh
        self.z_cell, self.z_face = self.ConstructMesh() # z_cell contains the center  point of the cells. z_face contains the face values of the cells.

    def ConstructMesh(self): 
        N_faces = self.Nz + 1 + 2*self.Ng # Total Number of faces including ghost cells.
        z_face  = np.linspace(self.left_boundary-self.Ng*self.dz, self.right_boundary+self.Ng*self.dz, N_faces)
        z_cell  = z_face[:-1] + 0.5*self.dz # Center points of the cells.
   
        return z_cell, z_face
  