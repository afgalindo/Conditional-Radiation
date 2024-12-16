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

    def compute_RK(self,Er,F, dt): # runge-kutta
        #------------------------------------------------------------------
        # RK-step                                                         #
        #------------------------------------------------------------------
        Er_next =Er + dt*self.residual.Compute_Residual_Er(F)  
        #------------------------------------------------------------------
        F_next  =F + dt*self.residual.Compute_Residual_F(Er)
        #------------------------------------------------------------------
        Er[:]=Er_next
        F[:]=F_next
        return Er, F
        
    # def compute_dg_solution(self,u,advection_coefficient,T):
    #      current_time=0.0
    #      while current_time <T:
    #          dt = self.compute_dt(current_time,T)
    #          self.compute_RK(advection_coefficient,u,dt)
    #          current_time += dt
    #      return u    
    
    #Functions below for testing purpouses
    def evaluate(self, arr, xx): # this will calculate the summation of the (array * x^p) where degree p
        pol_sum = 0.0
        for p in range(self.basis.degree+1): # degree k
            pol_sum += arr[p] *self.basis.basis_at(p,xx)
        return pol_sum
    
    




