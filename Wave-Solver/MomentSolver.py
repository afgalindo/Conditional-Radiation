from operator import itemgetter
from firedrake import *
from firedrake.petsc import PETSc
import numpy as np
import matplotlib.pyplot as plt
import firedrake.pyplot as fplt
from math import pi
from time import ctime
import os

class MomentSolver:
    def __init__(self, mesh_params, fem_params,time_params, problem_params,
                 initial_Er, exact_Er,
                 initial_F, exact_F):

        self.mesh_params = mesh_params
        self.fem_params = fem_params
        self.time_params = time_params
        self.problem_params = problem_params
        self.initial_Er = initial_Er
        self.exact_Er = exact_Er
        self.initial_F = initial_F
        self.exact_F = exact_F
        self.setup_problem()


    def setup_problem(self):
        """
        Set up the problem parameters and finite element spaces.
        """
        self.left, self.right, self.Nx = itemgetter("left", "right", "Nx")(self.mesh_params)
        self.degree, self.DGtype       = itemgetter("degree", "variant")(self.fem_params)
        self.Tmax, self.CFL            = itemgetter("Tmax", "CFL")(self.time_params)
        self.epsilon                   = self.problem_params["epsilon"]

        self.Lx                        = self.right - self.left
        self.h                         = self.Lx / self.Nx

        #self.mesh                      = IntervalMesh(self.Nx, self.Lx)
        self.mesh                      = PeriodicIntervalMesh(self.Nx, self.Lx)
        self.x                         = SpatialCoordinate(self.mesh)
        self.n_                        = FacetNormal(self.mesh)
        self.n                         = self.n_[0]          

        fe                             = FiniteElement("DG", "interval", self.degree, variant=self.DGtype)
        #self.V                         = FunctionSpace(self.mesh, fe)
        self.V                         = FunctionSpace(self.mesh, "DG",self.degree)
        #self.W                         = VectorFunctionSpace(self.mesh, "CG", 1, dim=2)

        self.eps_inv                   = Constant(1.0 / self.epsilon)

        self.dt                        = 0.00001#self.CFL * self.h**2
        self.dtc                       = Constant(self.dt)
        self.Edd       = Function(self.V).interpolate(1.0/3.0)
        self.wave_speed = sqrt(1.0/3.0)
        #self.wave_speed = conditional(self.Edd('+')>self.Edd('-'),sqrt(self.Edd('+')),sqrt(self.Edd('-'))) # maximum wave speed for the (Er,F) system
        # Er is the energy function
        self.Er        = Function(self.V).interpolate(self.initial_Er(self.x[0]))
        self.Er_trial  = TrialFunction(self.V)
        self.Er_np1, self.Er_prev, self.dLEr = Function(self.V), Function(self.V), Function(self.V)
        self.tau       = TestFunction(self.V)
        # F is the flux function
        self.F        = Function(self.V).interpolate(self.initial_F(self.x[0]))
        self.F_trial  = TrialFunction(self.V)
        self.F_np1, self.F_prev, self.dLF = Function(self.V), Function(self.V), Function(self.V)
        self.theta    = TestFunction(self.V)
        # For the source term
        self.source   = Function(self.V).assign(0.0)  # Source term
        # ARtificial source terms for testing purposes
        self.source_Er = Function(self.V) #Just a placeholder
        self.source_F  = Function(self.V) # Just a placeholder

        ########################
        # THis is for RK2
        ########################
        self.Er_n = Function(self.V)
        self.F_n  = Function(self.V)
        self.dLEr_1 = Function(self.V)
        self.dLF_1  = Function(self.V)    
        ########################
    ################################################################
    def setup_variational_problem_Er_F(self):

        # self.RHS_Er = self.eps_inv*(self.F*grad(self.tau)[0]*dx+(avg(self.F)-0.5*self.wave_speed*jump(self.Er,self.n))*jump(self.tau,self.n)*dS)+(self.source_Er * self.tau)*dx
        
        # self.L_Er = LinearVariationalProblem(self.tau*self.Er_trial*dx, self.RHS_Er, self.dLEr)
        # # For F
        # self.RHS_F = self.eps_inv*(self.Edd*self.Er*grad(self.theta)[0]*dx+(avg(self.Edd*self.Er)-0.5*self.wave_speed*jump(self.F,self.n))*jump(self.theta,self.n)*dS)+(self.source_F*self.theta)*dx
        # self.L_F = LinearVariationalProblem(self.theta*self.F_trial*dx, self.RHS_F, self.dLF)
        # ###################################################
        # self.Er_solver = LinearVariationalSolver(self.L_Er)
        # self.F_solver  = LinearVariationalSolver(self.L_F)
        # set up for Er and F
        # Volume term 
        self.RHS_Er = self.F*grad(self.tau)[0]*dx
        # Surface term 
        self.RHS_Er -= (avg(self.F)-0.5*self.wave_speed*jump(self.Er,self.n))*jump(self.tau,self.n)*dS 
        # Scale right hand side by 1/epsilon
        self.RHS_Er = self.eps_inv * self.RHS_Er
        # Source only for testing purposes
        self.RHS_Er += self.source_Er * self.tau * dx
        self.L_Er = LinearVariationalProblem(self.tau*self.Er_trial*dx, self.RHS_Er, self.dLEr)
        # Right Hand Side and Linear Variational Problem for F
        # Volume terms
        self.RHS_F = self.Edd*self.Er*grad(self.theta)[0]*dx
        # Interior surface terms of the Right Hand Side for F
        self.RHS_F -= (avg(self.Edd*self.Er)-0.5*self.wave_speed*jump(self.F,self.n))*jump(self.theta,self.n)*dS
        # Add manufactyured source if needed
        # Scale right hand side by 1/epsilon
        self.RHS_F = self.eps_inv * self.RHS_F
        self.RHS_F += self.source_F * self.theta *dx
        self.L_F = LinearVariationalProblem(self.theta*self.F_trial*dx, self.RHS_F, self.dLF)
        
        self.Er_solver = LinearVariationalSolver(self.L_Er)
        self.F_solver  = LinearVariationalSolver(self.L_F)
    ################################################################
    # Update the RHS and boundary conditions at each time step
    ###############################################################################
    def update_RHS(self,t):
        print(f"Updating RHS at t={t:.4f}")        
        self.source_Er.project(-2.0*sin(self.x[0]+t))
        self.source_F.project(-(4.0/3.0)*sin(self.x[0]+t))

    ###################################################################
    def run(self):
        t = 0
        count = 0
        verbosefreq = 10
        print_ = PETSc.Sys.Print
 

        rk= 2 # 1 for Forward Euler, 2 for RK2
        ################################################################################
        # Forward Euler time stepping
        print("time step")
        print(self.dt)
        if (rk == 1):
            ################################################################################
            while t < self.Tmax:
                if (count % verbosefreq) == 0:
                    print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")

                if t + self.dt > self.Tmax:
                    self.dtc.assign(self.Tmax - t)
                print(self.dtc)
                # 1) Update BC and rebuild variational problems *before* solving
                self.update_RHS(t)
                self.setup_variational_problem_Er_F()


                self.Er_solver.solve()
                self.F_solver.solve()
                self.Er_np1 = self.Er + self.dtc * self.dLEr
                self.F_np1 = self.F + self.dtc * self.dLF

                # 3) Assign new fields
                self.Er.assign(self.Er_np1)
                self.F.assign(self.F_np1)

                #  4) Update time and counter
                t += float(self.dtc)
                count += 1
           
            print_(f"Finished at t = {t:.4f}")
        elif (rk == 2):
            ###################################################################
            # Runge Kutta 2nd order time stepping
            ####################################################################
            while t < self.Tmax:
                if (count % verbosefreq) == 0:
                    print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")

                if t + self.dt > self.Tmax:
                    self.dtc.assign(self.Tmax - t)
                
                print(self.dtc)

                # First store current values 
                self.Er_n.assign(self.Er)
                self.F_n.assign(self.F)
                # Stage 1
                self.update_RHS(t)
                self.setup_variational_problem_Er_F()  
                #%%%%%%%%%%%%%%%%%%%%%
                self.Er_solver.solve()
                self.F_solver.solve()
                self.dLEr_1.assign(self.dLEr)
                self.dLF_1.assign(self.dLF)
                #%%%%%%%%%%%%%%%%%%%%%%
                # Midpoint update
                #%%%%%%%%%%%%%%%%%%%%%
                self.Er.assign(self.Er + 0.5*self.dtc * self.dLEr_1)
                self.F.assign(self.F + 0.5*self.dtc * self.dLF_1)
                # Stage 2
                self.update_RHS(t + 0.5*float(self.dtc))
                self.setup_variational_problem_Er_F()  
                self.Er_solver.solve()
                self.F_solver.solve()
                # Full step update
                self.Er_np1.assign(self.Er_n + self.dtc * self.dLEr)
                self.F_np1.assign(self.F_n + self.dtc * self.dLF)
                #%%%%%%%%%%%%%%%%%%%%%%
                self.Er.assign(self.Er_np1)
                self.F.assign(self.F_np1)
                #%%%%%%%%%%%%%%%%%%%%%%
                #  4) Update time and counter
                t += float(self.dtc)
                count += 1     
        exact_Er = Function(self.V).interpolate(self.exact_Er(self.x[0], self.Tmax))
        exact_F  = Function(self.V).interpolate(self.exact_F(self.x[0], self.Tmax))
        L2_norm_Er = sqrt(assemble((self.Er -exact_Er)*(self.Er -exact_Er)*dx))
        L2_norm_F  = sqrt(assemble((self.F -exact_F)*(self.F -exact_F)*dx))
        print_(f"L2 error Er = {L2_norm_Er:.10e}")
        print_(f"L2 error F  = {L2_norm_F:.10e}")

        print_(f"Finished at t = {t:.4f}")
    def plot(self, num_plot_points=10000):
        """
        Plot numerical and exact solutions for ρ(x, μ), Er(x), and F(x).
        """
        # Create directory "Plots" if it doesn't exist
        plot_dir = "Plots"
        os.makedirs(plot_dir, exist_ok=True)
        # Evaluation points for plotting 
        x_vals = np.linspace(self.left, self.right, num_plot_points)
        # Create a VertexOnlyMesh for point evaluation
        points =[ [x] for x in x_vals]
        vom = VertexOnlyMesh(self.mesh,points)
        # You need to use this space to evaluate at points using VertexOnlyMesh
        P0DG = FunctionSpace(vom,"DG",0)
        # Interpolate numerical solutions onto the VertexOnlyMesh for plotting


        # Plot Er(x)
        exact_Er_vals =[self.exact_Er(x, self.Tmax) for x in x_vals]
        Er_data = assemble(interpolate(self.Er,P0DG)) 
        plt.figure(figsize=(8, 5))
        plt.plot(x_vals, Er_data.dat.data_ro, label="DG $E_r$", linewidth=2)
        plt.plot(x_vals, exact_Er_vals, label="Exact $E_r$", linestyle='--', linewidth=2)
        plt.xlabel("x")
        plt.ylabel(r"$E_r(x)$")
        plt.title(f"$E_r$ at t = {self.Tmax:.4f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"Er_vs_exact_t_{self.Tmax:.4f}.png"))
        plt.close()

        # Plot F(x)
        exact_F_vals =[self.exact_F(x, self.Tmax) for x in x_vals]
        F_data = assemble(interpolate(self.F,P0DG))
        plt.figure(figsize=(8, 5))
        plt.plot(x_vals, F_data.dat.data_ro, label="DG $F$", linewidth=2)
        plt.plot(x_vals, exact_F_vals, label="Exact $F", linestyle='--', linewidth=2)
        plt.xlabel("x")
        plt.ylabel(r"$F(x)$")
        plt.title(f"$F$ at t = {self.Tmax:.4f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"F_vs_exact_t_{self.Tmax:.4f}.png"))
        plt.close()

    # Add these methods to your MomentSolver class:

    def save_reference_solution(self, filename="reference_solution.txt"):
        """
        Save Er and F solutions to a text file for later use as reference.

        Parameters:
        -----------
        filename : str
            Output filename (should end in .txt)
        """
        # Create directory if needed
        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

        # Get the raw data from the functions
        Er_data = self.Er.dat.data_ro
        F_data = self.F.dat.data_ro

        # For DG spaces, we need to get coordinates at the DOF locations
        # Create a coordinate function in the same space
        coords_func = Function(self.V)
        coords_func.interpolate(self.x[0])
        x_coords = coords_func.dat.data_ro

        # Combine into array: [x, Er, F]
        data_array = np.column_stack((x_coords, Er_data, F_data))

        # Create header with metadata
        header = f"""Reference Solution
        Time: {self.Tmax}
        Nx: {self.Nx}
        Degree: {self.degree}
        Epsilon: {self.epsilon}
        Left: {self.left}
        Right: {self.right}
        Columns: x  Er  F"""

        # Save to text file
        np.savetxt(filename, data_array, 
                    header=header,
                    fmt='%.16e',  # High precision
                    delimiter='\t')

        print(f"Reference solution saved to {filename}")
        print(f"  {len(Er_data)} data points")


    def load_reference_solution(self, filename="reference_solution.txt"):
        """
        Load Er and F reference solutions from text file.

        Parameters:
        -----------
        filename : str
            Input filename (should end in .txt)
        
        Returns:
        --------
        tuple : (x_ref, Er_ref, F_ref)
            Arrays containing x coordinates and reference solutions
        """
        # Load the data
        data = np.loadtxt(filename)
    
        x_ref = data[:, 0]
        Er_ref = data[:, 1]
        F_ref = data[:, 2]
    
        print(f"Reference solution loaded from {filename}")
        print(f"  {len(x_ref)} data points")
    
        return x_ref, Er_ref, F_ref


    def compute_error_vs_reference(self, filename="reference_solution.txt"):
        """
        Compute L2 error between current solution and reference solution from file.
    
        Parameters:
        -----------
        filename : str
            Reference solution filename
        
        Returns:
        --------
        tuple : (L2_error_Er, L2_error_F)
         """
    
        # Load reference data
        x_ref, Er_ref_data, F_ref_data = self.load_reference_solution(filename)
    
        # Create Functions to hold the reference solution
        Er_ref = Function(self.V)
        F_ref = Function(self.V)
    
        # Interpolate reference data onto current mesh
        # This assumes the reference was computed on the same mesh
        Er_ref.dat.data[:] = Er_ref_data
        F_ref.dat.data[:] = F_ref_data

        # Compute L2 errors
        L2_error_Er = sqrt(assemble((self.Er - Er_ref) * (self.Er - Er_ref) * dx))
        L2_error_F = sqrt(assemble((self.F - F_ref) * (self.F - F_ref) * dx))

        print(f"L2 error vs reference:")
        print(f"  Er: {L2_error_Er:.10e}")
        print(f"  F:  {L2_error_F:.10e}")
    
        return L2_error_Er, L2_error_F
    
    def compute_error_vs_reference_space(self, filename="reference_solution.txt"):
        """
        Compute L2 error between current solution and reference solution from file.
    
        Parameters:
        -----------
        filename : str
            Reference solution filename
        
        Returns:
        --------
        tuple : (L2_error_Er, L2_error_F)
         """
    
        # Load reference data
        x_ref, Er_ref_data, F_ref_data = self.load_reference_solution(filename)
    
        mesh_ref = PeriodicIntervalMesh(160, self.Lx)
        V_ref = FunctionSpace(mesh_ref, "DG", self.degree)
        # Create Functions to hold the reference solution
        Er_ref = Function(V_ref)
        F_ref = Function(V_ref)
    
        # Interpolate reference data onto current mesh
        # This assumes the reference was computed on the same mesh
        Er_ref.dat.data[:] = Er_ref_data
        F_ref.dat.data[:] = F_ref_data
        # Interpolate solution to reference solution mesh
        Er_proj = interpolate(self.Er, V_ref)
        F_proj  = interpolate(self.F, V_ref)
        # Compute L2 errors
        L2_error_Er = sqrt(assemble((Er_proj - Er_ref) * (Er_proj - Er_ref) * dx(domain=mesh_ref)))
        L2_error_F = sqrt(assemble((F_proj - F_ref) * (F_proj - F_ref) * dx(domain=mesh_ref)))

        print(f"L2 error vs reference:")
        print(f"  Er: {L2_error_Er:.10e}")
        print(f"  F:  {L2_error_F:.10e}")
    
        return L2_error_Er, L2_error_F

# Example usage:

"""
# === SAVING A REFERENCE SOLUTION ===
# After running your solver with fine resolution:
solver = MomentSolver(mesh_params, fem_params, time_params, problem_params,
                      initial_Er, exact_Er, initial_F, exact_F)
solver.run()
solver.save_reference_solution("reference_solutions/fine_mesh.txt")


# === LOADING AND COMPARING TO REFERENCE ===
# In a later run with the SAME mesh parameters:
solver2 = MomentSolver(mesh_params, fem_params, time_params, problem_params,
                       initial_Er, exact_Er, initial_F, exact_F)
solver2.run()

# Compute error against reference
L2_Er, L2_F = solver2.compute_error_vs_reference("reference_solutions/fine_mesh.txt")


# === USING IN YOUR run() METHOD ===
# At the end of run(), you can add:

# Save current solution as reference
# self.save_reference_solution("reference_solutions/current.txt")

# Or compare to existing reference
# L2_Er, L2_F = self.compute_error_vs_reference("reference_solutions/fine_mesh.txt")
"""
