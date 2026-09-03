import numpy as np
from scipy.optimize import root
from scipy import sparse
from Mesh import Mesh 
# This class constructs the functions to handle the staggered finite volume methods.
# It contains functionality to interpolate a function at the cell center and/or faces of the cells.


class StaggeredFV:
    def __init__(self, quadrature, mesh):
        self.quadrature    = quadrature
        self.mesh          = mesh
        self.Nz            = self.mesh.Nz 
        self.N_faces       = self.mesh.N_faces
        self.dz            = self.mesh.dz  
        self.z_cell        = self.mesh.z_cell
        self.z_face        = self.mesh.z_face
        self.D_faces       = None                #This computes the finite differences of quant. in faces
        self.D_cells       = None                #This computes the finite differences of quant. in cells.
        self.Construct_D_matrices()              #Construct the differentiation matrices
    # Construct the matrix that differentiates d(VW)/dz for quantities  (Assuming periodic BC)
    # defined on the center cells.
    def Construct_D_weight(self, V):
        " Construct D_F"
        # V will be the Eddington factor that is defined on the cell centers.
        idz_cell = np.arange(1, self.Nz)
        row_D    = np.concatenate((idz_cell, idz_cell))
        col_D    = np.concatenate((idz_cell, idz_cell-1))
        data_D   = np.concatenate((V[idz_cell], -V[idz_cell-1]))/self.dz
        D_weight = sparse.coo_matrix((data_D, (row_D, col_D)), shape=(self.N_faces, self.Nz)).tocsr()
        return D_weight
    # Construct the matrix that differentiates quantities in the faces. 
    def Construct_D_matrices(self):
        idz         = np.arange(self.Nz)
        row         = np.tile(idz, 2)
        col         = np.concatenate((idz, idz + 1))
        data        = np.repeat([-1, 1], self.mesh.Nz)/self.dz
        self.D_faces= sparse.coo_matrix((data, (row, col)), shape=(self.Nz, self.N_faces)).tocsr()
        self.D_cells= self.Construct_D_weight(np.ones_like(self.z_cell))
    # Interpolate a function at the cell center of the cells.
    # This will be used for initialization of:
    # *energy Er.
    # *temperature T.
    # *conditional distribution at each gauss point.
    def Interpolate_In_Cell(self, func):
        # Evaluate the function at the cell center of the cells.
        f_h= func(self.z_cell)
        return f_h
    # Interpolate a function at the face value of the cells. 
    # This will be used for initialization of the flux F.
    def Interpolate_On_Face(self, func):
        # Evaluate the function at the face values of the cells.
        f_h = func(self.z_face)
        return f_h
   #========================================
    # Takes as a parameter a quantity that is defined on the faces
    # and computes its finite difference. It is defined on the interior of the 
    # mesh,
    def grad_face(self,V):
        dVdz  = self.D_faces @ V# Compute derivate of the flux F at the cell centers.
        return dVdz
    #===================================================
    # Takes as a parameter two quantities V and W and  that are 
    # defined on the interior cells and computes d(VW)/dz 
    # It is defined on the faces of the mesh. FOR NOW WE ARE ASSUMING PERIODIC BC
    #========================================
    def grad_int(self,W, W_L, W_R):
        dWdz     = self.D_cells @ W 
        dWdz[0]    = 2.0*(W[0]-W_L)/self.dz
        dWdz[-1]   = 2.0*(W_R-W[-1])/self.dz
        return dWdz
    #===================================================
    # Slope-limited gradients.
    #===================================================
    @staticmethod
    def minmod(a, b):
        """Two-argument minmod: smaller-magnitude value if a,b share sign, else 0."""
        same_sign = (a * b) > 0
        return np.where(same_sign, np.where(np.abs(a) < np.abs(b), a, b), 0.0)

    def grad_int_limited(self, W, W_L, W_R):
        """Same as grad_int, but interior face-gradients are minmod-limited
        against their immediate left/right neighboring face-gradients."""
        dWdz = self.grad_int(W, W_L, W_R)
        limited = dWdz.copy()
        if len(dWdz) >= 3:
            left   = dWdz[:-2]
            center = dWdz[1:-1]
            right  = dWdz[2:]
            limited[1:-1] = self.minmod(self.minmod(center, left), right)
        return limited

    #===================================================
    # Other functionality here.
    #===================================================
    def L2_norm_center(self, V):
         norm = np.sqrt(np.sum(V**2)*self.dz)
         return norm