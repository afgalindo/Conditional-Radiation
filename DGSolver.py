import numpy as np
from Basis import Basis
from Mesh import Mesh 
from Quadrature import Quadrature
from Residual import Residual


class DGSolver:
    def __init__(self,mesh,basis,quadrature,sigma,cv,eps):
        self.mesh=mesh
        self.N_x=self.mesh.N_x
        self.basis=basis
        self.k=self.basis.degree
        self.quadrature=quadrature                      
        self.residual=Residual(mesh,basis,quadrature,sigma,cv,eps)
        # Define parameter
    #Computes dt in each time step.
    def compute_dt(self,current_time, Time):
       cfl = 0.001  #CFL constant
       dt = cfl * self.mesh.dx # define delta_t
       if current_time + dt > Time:
           dt = Time - current_time
       return dt

    def compute_RK(self,rho,Er,F,dt): # runge-kutta TVD3 RK 
        #------------------------------------------------------------------
        # Compute Eddington factor                                         
        #------------------------------------------------------------------
        eddington =self.residual.Compute_Eddington_factor(rho)
        #------------------------------------------------------------------
        # RK-step                                                         #
        #------------------------------------------------------------------
        residual_rho = self.residual.Compute_Residual_rho(rho, eddington, Er, F)
        residual_Er, residual_F = self.residual.Compute_Residuals_Er_and_F(eddington, Er,F)
        #------------------------------------------------------------------
        rho_1 = rho + dt*residual_rho
        Er_1 = Er + dt*residual_Er
        F_1  = F + dt*residual_F
        # Enforce boundary conditions
        self.residual.Enforce_boundary_conditions(Er_1)
        self.residual.Enforce_boundary_conditions(F_1)
        for b in range(self.quadrature.N_quad):
            self.residual.Enforce_boundary_conditions(rho_1[b,:])
        #------------------------------------------------------------------
        Er[:] = Er_1
        F[:] = F_1
        rho[:,:] = rho_1

        return rho, Er, F
        # #t_1 = current_time + dt
        # #------------------------------------------------------------------
        # # RK step 2
        # #------------------------------------------------------------------
        # Er_2 = 0.75*Er + 0.25*Er_1 + 0.25*dt*self.residual.Compute_Residual_Er(Er_1,F_1)
        # #------------------------------------------------------------------
        # F_2  =  0.75*F + 0.25*F_1 + 0.25*dt*self.residual.Compute_Residual_F(Er_1,F_1)
        # #------------------------------------------------------------------
        # # Enforce boundary conditions
        # self.residual.Enforce_boundary_conditions(Er_2)
        # self.residual.Enforce_boundary_conditions(F_2)
        # #t_2=current_time+0.5*dt
        # #------------------------------------------------------------------
        # # RK step 3
        # #------------------------------------------------------------------
        # Er_next = (1.0/3.0)*Er + (2.0/3.0)*Er_2 + (2.0/3.0)*dt*self.residual.Compute_Residual_Er(Er_2,F_2)
        # #------------------------------------------------------------------
        # F_next  = (1.0/3.0)*F + (2.0/3.0)*F_2 + (2.0/3.0)*dt*self.residual.Compute_Residual_F(Er_2,F_2)
        # #------------------------------------------------------------------
        # # Enforce boundary conditions
        # self.residual.Enforce_boundary_conditions(Er_next)
        # self.residual.Enforce_boundary_conditions(F_next)
        #t_3=t_2+0.5*dt
        #------------------------------------------------------------------
        # Er[:]=Er_next
        # F[:]= F_next
        #return Er, F
        
   
    

    
    




