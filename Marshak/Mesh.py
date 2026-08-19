import numpy as np
# Constructs a mesh of interior and cell values for a staggered Finite-Volume method.
# left_boundary: the left boundary of the domain
# right_boundary: the right boundary of the domain
# Nz:      Number of interior cells
# N_faces: Number of faces mesh.
class Mesh:
    def __init__(self, left_boundary, right_boundary, Nz):
        self.left_boundary      = left_boundary
        self.right_boundary     = right_boundary
        self.interval_length    = right_boundary-left_boundary
        self.Nz                 = Nz
        self.N_faces            = Nz+1 
        self.dz                 = (self.right_boundary - self.left_boundary) / self.Nz
        # Construct the interior and cell values for the mesh
        self.z_cell, self.z_face, self.z_cell_ext, self.z_left_ext, self.z_right_ext = self.ConstructMesh() # z_cell contains the center  point of the cells. z_face contains the face values of the cells.
        self.idz                     = np.arange(-1, Nz + 1)  # [-1, 0, 1, ..., Nz-1, Nz] # Used for BC in SL setting

    def ConstructMesh(self): 
        dz_half = 0.5*self.dz
        z_face  = np.linspace(self.left_boundary, self.right_boundary, self.N_faces)
        z_cell  = z_face[:-1] + 0.5*self.dz # Center points of the cells.
        z_cell_ext   = np.concatenate(([self.left_boundary - dz_half], z_cell, [self.right_boundary + dz_half])) # This is used to handle BC in SL
        z_left_ext   = np.concatenate(([self.left_boundary - dz_half], z_cell))
        z_right_ext  = np.concatenate((z_cell, [self.right_boundary + dz_half]))
        return z_cell, z_face, z_cell_ext, z_left_ext, z_right_ext
  