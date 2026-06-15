import numpy as np
from scipy.optimize import root
from scipy.sparse import coo_matrix
from Mesh import Mesh 
# This class constructs the functions to handle the staggered finite volume methods.
# It contains functionality to interpolate a function at the cell center and/or faces of the cells.

# def Edd_(z,t):
#     value = 0.0 
#     if (t==0):
#         value = 1.0/3.0
#     else:
#         value = (2.0/3.0+0.4*np.sin(z)*((t**2-2)*np.sin(t)+2.0*t*np.cos(t))/t**3)/(2.0+0.4*np.sin(z)*np.sin(t)/t)
#     return value
class StaggeredFV:
    def __init__(self, quadrature, mesh):
        self.quadrature    = quadrature
        self.mesh          = mesh 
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
    #===================================================
    # Takes as a parameter a quantity that is defined on the interior cells
    # and computes its finite difference. It is defined on the faces of the 
    # mesh,
    def grad_int(self,W):
        f_idz = self.idz_int_faces
        dWdz  = (W[f_idz]-W[f_idz-1])/self.dz 
        return dWdz
    #========================================
    # Takes as a parameter a quantity that is defined on the faces
    # and computes its finite difference. It is defined on the interior of the 
    # mesh,
    def grad_face(self,V):
        c_idz = self.idz_int_cell
        dVdz  = (V[c_idz+1]-V[c_idz])/self.dz# Compute derivate of the flux F at the cell centers.
        return dVdz

    #------------------------------------------------------------
    def Compute_Residual_Er(self, Er, F, epsilon):
        "Calculates the residual for the energy at the cell centers."
        residual_Er        = np.zeros_like(Er)
        c_idz              = self.idz_int_cell
        residual_Er[c_idz] = -self.grad_face(F)/epsilon #+ source/epsilon**2 # Compute the residual for the energy Er at the cell centers.
        return residual_Er
    #------------------------------------------------------------
    def Compute_Residual_F(self, Er, F, Edd, epsilon):
        "Calculates the residual for the flux at the faces of the cells."
        residual_F                     = np.zeros_like(F)
        f_idz                          = self.idz_int_faces
        P                              = Edd*Er
        residual_F[f_idz]              = -self.grad_int(P)/epsilon 
        return residual_F
    #----------------------------------------------------------------------------
    def Enforce_Periodic_BC_rho(self,rho):
        # Enforce periodic boundary conditions for the energy Er and flux F.
        # This will be used in the time-stepping loop to update the values of Er and F at the boundaries of the domain.
        # The periodic boundary conditions will be enforced by setting the values of Er and F at the ghost cells to be equal to the values at the corresponding interior cells.
        Ng = self.mesh.Ng
        rho[:,self.mesh.idz_cell[:Ng]]  = rho[:,self.mesh.idz_int_cell[-Ng:]]
        rho[:,self.mesh.idz_cell[-Ng:]] = rho[:,self.mesh.idz_int_cell[:Ng]]       
    #-------------------------------------------------------------------------------
    # Enforces Periodic_BC interior cells
    def Enforce_Periodic_BC_cell(self,W):
        # Enforce periodic boundary conditions for quantities defined in the interior points
        Ng = self.mesh.Ng
        W[self.mesh.idz_cell[:Ng]]     = W[self.mesh.idz_int_cell[-Ng:]]
        W[self.mesh.idz_cell[-Ng:]]    = W[self.mesh.idz_int_cell[:Ng]]
    # Enforce Periodic BOundary conditions in quantities defined on faces
    def Enforce_Periodic_BC_face(self,V):
        Ng = self.mesh.Ng
        V[self.mesh.idz_faces[:Ng]]     = V[self.mesh.idz_int_faces[-Ng:]]
        V[self.mesh.idz_faces[-Ng:]]    = V[self.mesh.idz_int_faces[:Ng]]
    #===================================================
    # Other functionality here.
    #===================================================
    def L2_norm_center(self, V):
         norm = np.sqrt(np.sum(V**2))*self.dz
         return norm

    #  # Enforces Markshaw wave bc
    # def Enforce_MW_BC(self, Er, F, T_incoming):
    #     # 1. Surface source (phi = T^4)
    #     phi_in = T_incoming**4
        
    #     # 2. Update the Physical Boundary Flux (Face 1)
    #     # We use Er[1] (first interior cell) to determine how much 
    #     # energy 'leaks' back out, which defines the net flux in.
    #     F[1] = 0.5 * (phi_in - Er[1])
        
    #     # 3. Update Left Ghost Cell Er[0]
    #     # This MUST use the NEW F[1] to be consistent.
    #     # Theoretical relation: Er_surface + 2*F_surface = 2*phi_in
    #     # Extrapolating to the ghost cell:
    #     Er[0] = 2.0 * phi_in - Er[1] - 4.0 * F[1]
    
    #     # 4. Handle outer ghost F[0] and right boundary
    #     F[0] = F[1] 
    #     F[-1] = 0.0
    #     F[-2] = 0.0   # Right physical boundary (Reflective)
    #     Er[-1] = Er[-2] # Right ghost energy
    # #==================================================
    # # Define algebraic equations for implicit inversion
    # #==================================================
    # def alg_equations(self,x,y,Er,T_n,sig,eps,Cv,dt):
    #     #x for Er
    #     # y for T
    #     f1 = (1.0+dt*sig/eps**2)*x-(dt*sig/eps**2)*(y**4)-Er
    #     f2 = y+(dt*sig/eps**2/Cv)*(y**4-x)-T_n
    #     return [f1, f2]
    # #==================================================
    # def algebraic_solver(self, Er_n, T_n, sig_Tn, eps, Cv, dt):
    #     # 'vars' is a single list [x, y]
    #     equations = lambda vars: self.alg_equations(vars[0], vars[1], Er_n, T_n, sig_Tn, eps, Cv, dt)
    
    #     # Use the previous time-step values as the initial guess for better convergence
    #     x0 = [Er_n, T_n] 
    #     sol = root(equations, x0)
    #     # sol.x contains the resulting array [Er_new, T_new]
    #     return sol.x[0], sol.x[1]
    # #==================================================
    # def Implicit_Er_T_solve(self,Er,T,sigma_T,dt,eps,Cv):
    #     c_idz              = self.idz_int_cell
    #     Er_next = np.zeros_like(T)
    #     T_next  = np.zeros_like(T)
    #     for i in c_idz:
    #         Er_next[i], T_next[i] = self.algebraic_solver(Er[i],T[i],sigma_T[i],eps, Cv, dt)
    #     return Er_next, T_next

    # #==================================================
    # def Alg_Equations_Moment_Temp(self,x,y,z,Er, F,T_n,sig,sig_half,eps,Cv,dt):
    #     # x for Er
    #     # y for F
    #     # z for T

    #     f1 = (1.0+dt*sig/eps**2)*x-(dt*sig/eps**2)*(y**4)-Er
    #     f2 = y+(dt*sig/eps**2/Cv)*(y**4-x)-T_n
    #     f3 = (1.0+dt*sig_half/eps**2)*y-(dt*sig_half/eps**2)*z- F
    #     return [f1, f2, f3]
    # #==================================================
    # def algebraic_solver(self, Er_n, T_n, sig_Tn, eps, Cv, dt):
    #     # 'vars' is a single list [x, y]
    #     equations = lambda vars: self.alg_equations(vars[0], vars[1], Er_n, T_n, sig_Tn, eps, Cv, dt)
    
    #     # Use the previous time-step values as the initial guess for better convergence
    #     x0 = [Er_n, T_n] 
    #     sol = root(equations, x0)
    #     # sol.x contains the resulting array [Er_new, T_new]
    #     return sol.x[0], sol.x[1]
    # #==================================================
    # # Computes the L2 norm of a quantity defined at the cell centers.
    # # This will be used to compute the stopping criterion for the nonlinear 
    # # solvers.
    # #==================================================
