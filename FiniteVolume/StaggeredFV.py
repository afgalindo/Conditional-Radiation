import numpy as np
from scipy.optimize import root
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
    def Compute_Residual_Er(self, Er, F, epsilon):
        "Calculates the residual for the energy at the cell centers."
        residual_Er        = np.zeros_like(Er)
        c_idz              = self.idz_int_cell
        dFdz               = (F[c_idz+1]-F[c_idz])/self.dz# Compute derivate of the flux F at the cell centers.
        #source             = (T[c_idz]**4-Er[c_idz]) # Compute the source term at the cell centers.
        residual_Er[c_idz] = -dFdz/epsilon #+ source/epsilon**2 # Compute the residual for the energy Er at the cell centers.
        return residual_Er
    #--------------------------------------------------------------
    # def Compute_Residual_T(self, Er, T, epsilon, Cv):
    #     "Calculates the residual for the Temperature at the cell centers."
    #     residual_T         = np.zeros_like(T)
    #     c_idz              = self.idz_int_cell
    #     source             = (T[c_idz]**4-Er[c_idz]) # Compute the source term at the cell centers.
    #     residual_T[c_idz]  = -source/Cv/epsilon**2 # Compute the residual for the temperature T
    #     return residual_T
    #------------------------------------------------------------
    def Compute_Residual_F(self, Er, F, epsilon):
        "Calculates the residual for the flux at the faces of the cells."
        residual_F                     = np.zeros_like(F)
        f_idz                          = self.idz_int_faces
        dEdz                           = (Er[f_idz]-Er[f_idz-1])/self.dz
        #source                         = -F[f_idz]
        residual_F[f_idz]              = -(1.0/3.0)*dEdz/epsilon #+ source/epsilon**2
        return residual_F
    #----------------------------------------------------------------------------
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

    # def Enforce_MW_BC(self, Er,F,T_incoming):
    #     # Markshaw wave Boundary conditions
    #     # Assuming Ng = 1
    #     #-----------------------------------------
    #     # Extract values for boundary
    #     #-----------------------------------------
    #     Er_0 = Er[0]
    #     Er_1 = Er[1]
    #     F_0  = F[0]
    #     #-----------------------------------------
    #     # Left boundary ghost points.
    #     #------------------------------------------
    #     F[0]  = 0.5*(T_incoming**4-0.5*(Er_0+Er_1))
    #     Er[0] = 2.0*T_incoming**4-Er_1-4.0*F_0
    
    #     #------------------------------------------
    #     # Right boundary ghost points
    #     F[-1] = 0.0
    #     Er[-1]= Er[-2]
    def Enforce_MW_BC(self, Er, F, T_incoming):
        # 1. Surface source (phi = T^4)
        phi_in = T_incoming**4
        
        # 2. Update the Physical Boundary Flux (Face 1)
        # We use Er[1] (first interior cell) to determine how much 
        # energy 'leaks' back out, which defines the net flux in.
        F[1] = 0.5 * (phi_in - Er[1])
        
        # 3. Update Left Ghost Cell Er[0]
        # This MUST use the NEW F[1] to be consistent.
        # Theoretical relation: Er_surface + 2*F_surface = 2*phi_in
        # Extrapolating to the ghost cell:
        Er[0] = 2.0 * phi_in - Er[1] - 4.0 * F[1]
    
        # 4. Handle outer ghost F[0] and right boundary
        F[0] = F[1] 
        F[-1] = 0.0
        F[-2] = 0.0   # Right physical boundary (Reflective)
        Er[-1] = Er[-2] # Right ghost energy
    #==================================================
    # Define algebraic equations for implicit inversion
    #==================================================
    def alg_equations(self,x,y,Er,T_n,sig,eps,Cv,dt):
        #x for Er
        # y for T
        f1 = (1.0+dt*sig/eps**2)*x-(dt*sig/eps**2)*(y**4)-Er
        f2 = y+(dt*sig/eps**2/Cv)*(y**4-x)-T_n
        return [f1, f2]
    #==================================================
    def algebraic_solver(self, Er_n, T_n, sig_Tn, eps, Cv, dt):
        # 'vars' is a single list [x, y]
        equations = lambda vars: self.alg_equations(vars[0], vars[1], Er_n, T_n, sig_Tn, eps, Cv, dt)
    
        # Use the previous time-step values as the initial guess for better convergence
        #x0 = [Er_n, T_n] 
        x0  = [1.0,1.0]
        sol = root(equations, x0)
        # sol.x contains the resulting array [Er_new, T_new]
        return sol.x[0], sol.x[1]
    #==================================================
    def Implicit_Er_T_solve(self,Er,T,sigma_T,dt,eps,Cv):
        c_idz              = self.idz_int_cell
        Er_next = np.zeros_like(T)
        T_next  = np.zeros_like(T)
        for i in c_idz:
            Er_next[i], T_next[i] = self.algebraic_solver(Er[i],T[i],sigma_T[i],eps, Cv, dt)
        return Er_next, T_next