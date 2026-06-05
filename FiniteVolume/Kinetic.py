import numpy as np
import os
from Mesh import Mesh
from StaggeredFV import StaggeredFV 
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
        #----------------------
        self.rho, self.Er, self.F, self.T = self.Initialize_Data(self.initial_rho, self.initial_Er, self.initial_F, self.initial_T)            
        #---------------------------------------------
        # I Think we need to keep track of the moments
        #----------------------------------------------
        self.Edd                = np.zeros_like(self.Er)
        self.moments_rho        = np.zeros((2,len(self.Er)))
        #self.time_integration   = TimeIntegration(self.quadrature,self.mesh, self.staggered_fv, self.epsilon, self.Cv, self.T_incoming,self.sigma)
        self.time_integration   = TimeIntegration_Implicit(self.quadrature,self.mesh, self.staggered_fv, self.epsilon, self.Cv, self.T_incoming,self.sigma)
        self.Final_Time         = Final_Time
        self.current_time       = 0.0 

    def Initialize_Data(self, rho_0 ,Er_0, F_0, T_0):
        N_mu = self.quadrature.N_mu
        mu   = self.quadrature.mu
        len_x= len(self.mesh.z_cell)
        rho  = np.zeros((N_mu,len_x)) # Array to store the conditional distribution for each discrete ordinate.
        for m in range(N_mu):
            rho_mu = lambda z: rho_0(z, mu[m])
            rho[m,:]=self.staggered_fv.Interpolate_In_Cell(rho_mu)
        Er   = self.staggered_fv.Interpolate_In_Cell(Er_0) # Interpolate the initial energy at the cell center of the cells.
        F    = self.staggered_fv.Interpolate_On_Face(F_0)  # Interpolate the initial flux at the faces of the cells.
        T    = self.staggered_fv.Interpolate_In_Cell(T_0)
        T[0] = self.T_incoming
        return rho, Er, F, T
    #===================================================
    def Eddington_Factor_Periodic(self,rho):
        weights = self.quadrature.w*self.quadrature.mu**2
        return weights @ rho
    
    def solve(self):
        while self.current_time < self.Final_Time:
            dt = self.time_integration.compute_dt(self.current_time, self.Final_Time)
            self.Edd = self.Eddington_Factor_Periodic(self.rho)
            #Edd= 1.0/3.0
            self.rho   = self.time_integration.Semi_Lagrangian_Evol(self.rho, self.Edd, self.Er, self.F, self.T ,dt)
            #self.rho   = self.time_integration.Semi_Lagrangian_Evol_Artificial(self.rho,self.current_time ,dt)
            #self.rho = self.time_integration.Semi_Lagrangian_Evol_Even_More_Artificial(self.rho,self.current_time,dt)
            # Compute moments to check conservation strategy
            #self.moments_rho = self.quadrature.Compute_Moments(self.rho)
            #self.Edd = self.staggered_fv.Eddington_Factor_Artificial(self.current_time)
            #self.Er, self.F, self.T = self.time_integration.compute_IMEX(self.Edd, self.Er, self.F, self.T, dt)
            self.Er, self.F, self.T = self.time_integration.Backward_Euler_moment_temperature(self.Edd, self.T, self.Er, self.F, dt)
            self.current_time += dt
            print(f"Current time: {self.current_time:.4f}")        
    def save_results(self, folder="Data"):
        """Saves Er and T to separate text files with Final_Time in the filename."""
        if not os.path.exists(folder):
            os.makedirs(folder)
        
        # Clean the time string for the filename (replace . with _ to avoid extension confusion)
        time_str = str(self.Final_Time).replace('.', '_')
        
        # Define paths
        er_path = os.path.join(folder, f"Er_time_{time_str}.dat")
        t_path  = os.path.join(folder, f"T_time_{time_str}.dat")
        
        # Save only the interior data (excluding ghost cells)
        # It's helpful to save the z-coordinates alongside the data
        c_idx = self.mesh.idz_int_cell
        z_int = self.mesh.z_cell[c_idx]
        
        # Stack as [z, data] columns
        np.savetxt(er_path, np.column_stack((z_int, self.Er[c_idx])), 
                   header="z_coordinate  Er_value", fmt="%.8e")
        np.savetxt(t_path, np.column_stack((z_int, self.T[c_idx])), 
                   header="z_coordinate  T_value", fmt="%.8e")
        
        print(f"Data saved to {folder}/ as Er_time_{time_str}.dat and T_time_{time_str}.dat")