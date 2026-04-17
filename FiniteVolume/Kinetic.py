import numpy as np
import os
from Mesh import Mesh
from StaggeredFV import StaggeredFV 
from TimeIntegration import TimeIntegration
# This class has the solver for the P1 model of radiation transport.
# Solver for the P1 model radiation transport. 
# Using Staggered Finite-Volume method for spatial discretization.
class Kinetic:
    def __init__(self, mesh, epsilon, Cv ,initial_Er, initial_F, initial_T, Final_Time):
        self.mesh               = mesh
        self.staggered_fv       = StaggeredFV(mesh)
        self.time_integration   = TimeIntegration(mesh, self.staggered_fv, epsilon, Cv)
        self.Er, self.F, self.T = self.Initialize_Data(initial_Er, initial_F, initial_T)            
        self.Final_Time         = Final_Time
        self.current_time       = 0.0 

    def Initialize_Data(self, initial_Er, initial_F, initial_T):
        Er = self.staggered_fv.Interpolate_In_Cell(initial_Er) # Interpolate the initial energy at the cell center of the cells.
        F = self.staggered_fv.Interpolate_On_Face(initial_F)  # Interpolate the initial flux at the faces of the cells.
        T = self.staggered_fv.Interpolate_In_Cell(initial_T)
        return Er, F, T

    def solve(self):
        while self.current_time < self.Final_Time:
            dt = self.time_integration.compute_dt(self.current_time, self.Final_Time)
            self.Er, self.F, self.T = self.time_integration.compute_RK(self.Er, self.F, self.T,dt)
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