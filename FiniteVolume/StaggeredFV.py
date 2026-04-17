import numpy as np
from Mesh import Mesh 
# This class constructs the functions to handle the staggered finite volume methods.
# It contains functionality to interpolate a function at the cell center and/or faces of the cells.
class StaggeredFV:
    def __init__(self, mesh):
        self.mesh = mesh 
        self.dz  = self.mesh.dz
        self.idz_cell      = self.mesh.idz_cell
        self.idz_faces     = self.mesh.idz_faces
        self.idz_int_cell  = self.mesh.idz_int_cell
        self.idz_int_faces = self.mesh.idz_int_faces    
        self.z_cell        = self.mesh.z_cell
        self.z_face        = self.mesh.z_face
    
    # Interpolate a function at the cell center of the cells.
    # This will be used for initialization of the energy Er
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
    #------------------------------------------------------------
    def Compute_Residual_Centers(self, Er, F, T, epsilon, Cv):
        "Calculates the residual for the energy and Temperature at the cell centers."
        residual_Er        = np.zeros_like(Er)
        residual_T         = np.zeros_like(T)
        c_idz              = self.idz_int_cell
        dFdz               = (F[c_idz+1]-F[c_idz])/self.dz# Compute derivate of the flux F at the cell centers.
        source             = (T[c_idz]**4-Er[c_idz]) # Compute the source term at the cell centers.
        residual_Er[c_idz] = -dFdz/epsilon + source/epsilon**2 # Compute the residual for the energy Er at the cell centers.
        residual_T[c_idz]  = -source/Cv/epsilon**2 # Compute the residual for the temperature T
        return residual_Er, residual_T
    #------------------------------------------------------------
    def Compute_Residual_Faces(self, Er, F, T,epsilon):
        "Calculates the residual for the flux at the faces of the cells."
        residual_F                     = np.zeros_like(F)
        f_idz                          = self.idz_int_faces
        dEdz                           = (Er[f_idz]-Er[f_idz-1])/self.dz
        source                         = -F[f_idz]
        residual_F[f_idz]              = -(1.0/3.0)*dEdz/epsilon + source/epsilon**2
        return residual_F
    
    def Enforce_Periodic_BC(self,Er,F,T):
        # Enforce periodic boundary conditions for the energy Er and flux F.
        # This will be used in the time-stepping loop to update the values of Er and F at the boundaries of the domain.
        # The periodic boundary conditions will be enforced by setting the values of Er and F at the ghost cells to be equal to the values at the corresponding interior cells.
        Ng = self.mesh.Ng
        Er[self.mesh.idz_cell[:Ng]]  =Er[self.mesh.idz_int_cell[-Ng:]]
        Er[self.mesh.idz_cell[-Ng:]] =Er[self.mesh.idz_int_cell[:Ng]]
        F[self.mesh.idz_faces[:Ng]]   =F[self.mesh.idz_int_faces[-Ng:]]
        F[self.mesh.idz_faces[-Ng:]]  =F[self.mesh.idz_int_faces[:Ng]]
        T[self.mesh.idz_cell[:Ng]]  =T[self.mesh.idz_int_cell[-Ng:]]
        T[self.mesh.idz_cell[-Ng:]] =T[self.mesh.idz_int_cell[:Ng]]