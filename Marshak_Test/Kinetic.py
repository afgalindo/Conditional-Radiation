import numpy as np
import os
from Mesh import Mesh
from StaggeredFV import StaggeredFV 
from timeit import default_timer as timer
#from TimeIntegration import TimeIntegration
from TimeIntegration_Implicit import TimeIntegration_Implicit
# This class has the solver for the P1 model of radiation transport.
# Solver for the P1 model radiation transport. 
# Using Staggered Finite-Volume method for spatial discretization.
class Kinetic:
    def __init__(self, quadrature, mesh, epsilon, Cv, T_incoming, sigma , initial_rho, initial_Er, initial_F, initial_T, Final_Time):
        self.quadrature         = quadrature
        self.mesh               = mesh
        self.staggered_fv       = StaggeredFV(quadrature, mesh)
        # Physical parameters
        #----------------------
        self.epsilon            = epsilon
        self.Cv                 = Cv
        self.T_incoming         = T_incoming
        self.sigma              = sigma
        #----------------------
        self.initial_rho        = initial_rho
        self.initial_Er         = initial_Er
        self.initial_F          = initial_F
        self.initial_T          = initial_T
                #---------------------------------------------
        # I Think we need to keep track of the moments
        #----------------------------------------------
        self.time_integration   = TimeIntegration_Implicit(self.quadrature,self.mesh, self.staggered_fv, self.epsilon, self.Cv, self.T_incoming,self.initial_T(self.mesh.right_boundary),self.sigma)
        self.Final_Time         = Final_Time
        self.current_time       = 0.0 
        #-------------------------
        # Boundary condition data
        #-------------------------
        self.rho, self.Er, self.F, self.T, self.bc = self.Initialize_Data(self.initial_rho, self.initial_Er, self.initial_F, self.initial_T, self.T_incoming)               
        self.Edd                = np.zeros_like(self.Er)
        self.moments_rho        = np.zeros((2,len(self.Er)))
    # Initializez data.
    def Initialize_Data(self, rho_0 ,Er_0, F_0, T_0, T_incoming):
        N_mu = self.quadrature.N_mu
        mu   = self.quadrature.mu
        rho  = np.zeros((N_mu,self.mesh.Nz)) # Array to store the conditional distribution for each discrete ordinate.
        for m in range(N_mu):
            rho_mu = lambda z: rho_0(z, mu[m])
            rho[m,:]=self.staggered_fv.Interpolate_In_Cell(rho_mu)
        Er   = self.staggered_fv.Interpolate_In_Cell(Er_0) # Interpolate the initial energy at the cell center of the cells.
        F    = self.staggered_fv.Interpolate_On_Face(F_0)  # Interpolate the initial flux at the faces of the cells.
        T    = self.staggered_fv.Interpolate_In_Cell(T_0)

        T_0_boundary = T_0(self.mesh.right_boundary) # Temperature at the right boundary of the domain.
        rho_L = 0.5*np.ones_like(mu)
        rho_R = 0.5*np.ones_like(mu)
        bc = self.time_integration.make_BC(rho_L,rho_R, T_incoming**4, T_0_boundary**4, 0.0, 0.0, 1.0/3.0, 1.0/3.0)
        return rho, Er, F, T, bc

    #--------------------------------------------------    
    def solve(self):
        start = timer()
        while self.current_time < self.Final_Time:
            dt = self.time_integration.compute_dt(self.T,self.current_time, self.Final_Time)
            self.rho, self.Er, self.F, self.T, self.bc = self.time_integration.Full_Iterative_Bacward_Euler(self.rho,self.Er,self.F,self.T,self.bc,dt)
            #self.rho, self.Er, self.F, self.T, self.bc = self.time_integration.Full_Iterative_Midpoint(self.rho,self.Er,self.F,self.T,self.bc,dt)
           
            self.current_time += dt
            print(f"Current time: {self.current_time:.4f}") 
        end = timer()
        print(f"Simulation completed in {end - start:.2f} seconds.")      
