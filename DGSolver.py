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
    def compute_dt(self,current_time, T):
       cfl = 0.1  #CFL constant
       dt = cfl * self.mesh.dx # define delta_t
       if current_time + dt > T:
           dt = T - current_time
       return dt

    def compute_RK(self,Er,F, dt): # runge-kutta TVD3 RK 
        #------------------------------------------------------------------
        # RK-step                                                         #
        #------------------------------------------------------------------
        Er_1 = Er + dt*self.residual.Compute_Residual_Er(Er,F)  
        #------------------------------------------------------------------
        F_1  = F + dt*self.residual.Compute_Residual_F(Er,F)
        #------------------------------------------------------------------
        Er_2 = 0.75*Er + 0.25*Er_1 + 0.25*dt*self.residual.Compute_Residual_Er(Er_1,F_1)
        #------------------------------------------------------------------
        F_2  =  0.75*F + 0.25*F_1 + 0.25*dt*self.residual.Compute_Residual_F(Er_1,F_1)
        #------------------------------------------------------------------
        Er_next = (1.0/3.0)*Er + (2.0/3.0)*Er_2 + (2.0/3.0)*dt*self.residual.Compute_Residual_Er(Er_2,F_2)
        #------------------------------------------------------------------
        F_next  = (1.0/3.0)*F + (2.0/3.0)*F_2 + (2.0/3.0)*dt*self.residual.Compute_Residual_F(Er_2,F_2)
        #------------------------------------------------------------------
        Er[:]=Er_next
        F[:]= F_next
        return Er, F
        
   
    
    #Functions below for testing purpouses
    def evaluate(self, arr, xx): # this will calculate the summation of the (array * x^p) where degree p
        pol_sum = 0.0
        for p in range(self.basis.degree+1): # degree k
            pol_sum += arr[p] *self.basis.basis_at(p,xx)
        return pol_sum
    
    




