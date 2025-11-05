from operator import itemgetter
from firedrake import *
from firedrake.petsc import PETSc
import numpy as np
import matplotlib.pyplot as plt
import firedrake.pyplot as fplt
from math import pi
from time import ctime
import os

class TransportSolver:
    def __init__(self, mesh_params, fem_params, quad_params, time_params, problem_params,
                 initial_rho, exact_rho,
                 initial_Er, exact_Er,
                 initial_F, exact_F, initial_T):

        self.mesh_params = mesh_params
        self.fem_params = fem_params
        self.quad_params = quad_params
        self.time_params = time_params
        self.problem_params = problem_params
        self.initial_rho= initial_rho
        self.exact_rho = exact_rho
        self.initial_Er = initial_Er
        self.exact_Er = exact_Er
        self.initial_F = initial_F
        self.exact_F = exact_F
        self.initial_T = initial_T
        self.setup_problem()


    def setup_problem(self):
        """
        Set up the problem parameters and finite element spaces.
        """
        self.left, self.right, self.Nx = itemgetter("left", "right", "Nx")(self.mesh_params)
        self.degree, self.DGtype       = itemgetter("degree", "variant")(self.fem_params)
        self.N                         = self.quad_params["N"]
        self.Tmax, self.CFL            = itemgetter("Tmax", "CFL")(self.time_params)
        self.epsilon                   = self.problem_params["epsilon"]

        self.Lx                        = self.right - self.left
        self.h                         = self.Lx / self.Nx

        self.mesh                      = IntervalMesh(self.Nx, self.Lx)
        self.x                         = SpatialCoordinate(self.mesh)
        self.n_                        = FacetNormal(self.mesh)
        self.n                         = self.n_[0]          

        # DG space for rho
        fe                             = FiniteElement("DG", "interval", self.degree, variant=self.DGtype)
        self.V                         = FunctionSpace(self.mesh, fe)
        
        # VECTOR CG SPACE for (Er, F) - This is the key change
        self.W                         = VectorFunctionSpace(self.mesh, "CG", 1, dim=2)
        
        self.mu_vals, self.w_vals      = np.polynomial.legendre.leggauss(self.N)
        self.pos_mu_idx               = [i for i in range(self.N) if (self.mu_vals[i] >= 0.0)]
        self.neg_mu_idx               = [i for i in range(self.N) if self.mu_vals[i] < 0.0]                     
        self.mu                        = [Constant(mui) for mui in self.mu_vals]
        self.w                         = [Constant(wi) for wi in self.w_vals]
        self.eps_inv                   = Constant(1.0 / self.epsilon)

        self.dt                        = self.CFL * self.h 
        self.dtc                       = Constant(self.dt)
        
        # Initialize rho fields (DG)

        # Eddington factor
        self.Edd       = Constant(1.0/3.0)
        self.wave_speed = sqrt(1.0/3.0)
        
        # ========================================================================
        # VECTOR CG for (Er, F) - Use the vector space consistently
        # ========================================================================
        self.U         = Function(self.W, name="Solution")      # Current solution
        self.U_exact   = Function(self.W, name="Exact_Solution" )# Exact solution for plotting
        self.U.interpolate(as_vector((self.x[0], self.x[0])))
        self.U_n       = Function(self.W, name="Solution_old")  # Previous time level
        self.U_np1     = Function(self.W, name="Solution_new")  # Next time level
        self.dLU       = Function(self.W)                       # Time derivative
        self.dLU_1     = Function(self.W)                       # RK2 stage 1
        
        # Trial and test functions for vector system
        self.U_trial   = TrialFunction(self.W)
        self.PHI       = TestFunction(self.W)
        
        # Split for use in weak forms (these are UFL expressions, not Functions)
        self.Er, self.F             = split(self.U)
        self.Er_n, self.F_n         = split(self.U_n)
        self.Er_np1, self.F_np1     = split(self.U_np1)
        self.Er_trial, self.F_trial = split(self.U_trial)
        self.tau, self.theta        = split(self.PHI)
        self.dLEr, self.dLF         = split(self.dLU)
        self.dLEr_1, self.dLF_1     = split(self.dLU_1)
        
        # Initialize with initial conditions
        # Need to use a temporary function to set initial conditions
        # Create a scalar CG space for interpolation
        #Er_temp = Function(V_scalar).interpolate(self.initial_Er(self.x[0]))
        #self.F_temp = Function(V_scalar).interpolate(self.initial_F(self.x[0]))
        #velocity = as_vector((0.5 - y, x - 0.5))
        #u = Function(W).interpolate(velocity)
        # Now assign to the vector function components
        #self.U.sub(0).assign(Er_temp)
        #self.U.sub(1).assign(self.F_temp)
        
        # Boundary conditions as Constants
        self.E_in  = Constant(self.initial_Er(self.left))
        self.F_in  = Constant(self.initial_F(self.left))
        self.E_out = Constant(self.initial_Er(self.right))
        self.F_out = Constant(self.initial_F(self.right))
        
        # Source terms (if needed for manufactured solutions)
        self.source_Er = Constant(0.0)
        self.source_F  = Constant(4.0/3.0)

    ################################################################
    def setup_variational_problem_Er_F(self):
        """
        Set up the coupled variational problem for (Er, F) using vector CG.
        This creates a single coupled linear system instead of two separate ones.
        
        We need: M * (dU/dt) = RHS
        where M is the mass matrix and RHS contains the spatial operators.
        """
        # Build the complete weak form with both equations
        # Remember: tau is test function for Er, theta is test function for F
        
        # Equation 1: ∂Er/∂t = -(1/ε)∂F/∂z + source_Er
        # Weak form: ∫ tau * (∂Er/∂t) dx = -(1/ε)∫ tau * ∂F/∂z dx + ∫ tau * source_Er dx
        # After integration by parts: = (1/ε)∫ dτ/dx * F dx - (1/ε)[tau*F]_boundary + source
        
        RHS_U = self.eps_inv * self.F * self.tau.dx(0) * dx
        # Boundary terms for Er equation
        RHS_U += self.eps_inv * (self.F_in * self.tau * ds(1) - self.F_out * self.tau * ds(2))
        # Source term for Er
        RHS_U += self.source_Er * self.tau * dx
        
        # Equation 2: ∂F/∂t = -(1/ε)∂(χ*Er)/∂z + source_F
        # Weak form: ∫ theta * (∂F/∂t) dx = -(1/ε)∫ theta * ∂(χ*Er)/∂z dx + ∫ theta * source_F dx
        # After integration by parts: = (1/ε)∫ dθ/dx * χ*Er dx - (1/ε)[theta*χ*Er]_boundary + source
        
        RHS_U += self.eps_inv * self.Edd * self.Er * self.theta.dx(0) * dx
        # Boundary terms for F equation
        RHS_U += self.eps_inv * self.Edd * (self.E_in * self.theta * ds(1) - self.E_out * self.theta * ds(2))
        # Source term for F
        RHS_U += self.source_F * self.theta * dx
        
        # Mass matrix: ∫(tau*Er_trial + theta*F_trial) dx
        # This can be written as inner(PHI, U_trial) * dx where PHI = (tau, theta), U_trial = (Er_trial, F_trial)
        self.mass_form = inner(self.PHI, self.U_trial) * dx
        
        # Create linear variational problem for the coupled system
        # Solves: mass_form = RHS_U  =>  M * dLU = RHS_U
        self.L_U = LinearVariationalProblem(self.mass_form, RHS_U, self.dLU)
        self.U_solver = LinearVariationalSolver(self.L_U, solver_parameters={
            'ksp_type': 'preonly',
            'pc_type': 'lu'
        })
    
    ################################################################
    def setup_variational_problem_Er_F_with_BCs(self):
        """
        Set up with strong Dirichlet BCs - this enforces boundary values exactly.
        """
        # Define Dirichlet BCs on the vector space
        bc_left_Er = DirichletBC(self.W.sub(0), self.E_in, 1)
        bc_left_F  = DirichletBC(self.W.sub(1), self.F_in, 1)
        bc_right_Er = DirichletBC(self.W.sub(0), self.E_out, 2)
        bc_right_F  = DirichletBC(self.W.sub(1), self.F_out, 2)
        
        bcs = [bc_left_Er, bc_left_F, bc_right_Er, bc_right_F]
        
        # Right-hand side (NO boundary integral terms when using strong BCs)
        # The boundary values are enforced directly in the solution vector
        RHS_U = self.eps_inv * self.F * self.tau.dx(0) * dx
        RHS_U += self.eps_inv * self.Edd * self.Er * self.theta.dx(0) * dx
        
        # Add source terms
        RHS_U += self.source_Er * self.tau * dx
        RHS_U += self.source_F * self.theta * dx
        
        # Mass matrix
        self.mass_form = inner(self.PHI, self.U_trial) * dx
        
        # Create problem with BCs
        self.L_U = LinearVariationalProblem(self.mass_form, RHS_U, self.dLU, bcs=bcs)
        self.U_solver = LinearVariationalSolver(self.L_U, solver_parameters={
            'ksp_type': 'preonly',
            'pc_type': 'lu'
        })
    
    ###################################################################
    def update_RHS(self, t):
        """Update boundary conditions and source terms."""
        print(f"Updating RHS at t={t:.4f}")
        
        # Update source terms (for manufactured solutions)
        self.source_Er.assign(0.0)
        self.source_F.assign(4.0/3.0)
        
        # Update boundary conditions
        self.E_in.assign(self.exact_Er(self.left,t))
        self.F_in.assign(self.exact_F(self.left,t))
        self.E_out.assign(self.exact_Er(self.right,t))
        self.F_out.assign(self.exact_F(self.right,t))
    
    ###################################################################
    def run(self):
        t = 0
        count = 0
        verbosefreq = 10
        print_ = PETSc.Sys.Print

        rk = 1  # 1 for Forward Euler, 2 for RK2
        
        if rk == 1:
            # Forward Euler
            while t < self.Tmax:
                if (count % verbosefreq) == 0:
                    print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")

                if t + self.dt > self.Tmax:
                    self.dtc.assign(self.Tmax - t)
                
                # Update RHS and rebuild problem
                self.update_RHS(t)
                self.setup_variational_problem_Er_F_with_BCs()

                # Solve for time derivative
                self.U_solver.solve()

                # Time advance: U_np1 = U + dt * dLU
                self.U_np1.assign(self.U + self.dtc * self.dLU)
                
                # Update solution
                self.U.assign(self.U_np1)

                t += float(self.dtc)
                count += 1

            print_(f"Finished at t = {t:.4f}")
            
        elif rk == 2:
            # RK2 time stepping
            while t < self.Tmax:
                if (count % verbosefreq) == 0:
                    print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")

                if t + self.dt > self.Tmax:
                    self.dtc.assign(self.Tmax - t)
                
                # Store current values
                self.U_n.assign(self.U)
                
                # Stage 1
                self.update_RHS(t)
                self.setup_variational_problem_Er_F()
                self.U_solver.solve()
                self.dLU_1.assign(self.dLU)
                
                # Midpoint update
                self.U.assign(self.U_n + 0.5 * self.dtc * self.dLU_1)
                
                # Stage 2
                self.update_RHS(t + 0.5 * float(self.dtc))
                self.setup_variational_problem_Er_F()
                self.U_solver.solve()
                
                # Full step update
                self.U_np1.assign(self.U_n + self.dtc * self.dLU)
                
                # Update solution
                self.U.assign(self.U_np1)
                
                t += float(self.dtc)
                count += 1
                
            print_(f"Finished at t = {t:.4f}")

    # def plot(self, num_plot_points=100):
    #     """
    #     Plot numerical solutions for Er(x) and F(x).
    #     """

    #     plot_dir = "Plots"
    #     os.makedirs(plot_dir, exist_ok=True)
        
    #     # Extract Er and F from vector function
    #     Er_func = self.U.sub(0)
    #     F_func = self.U.sub(1)
        
    #     # Exact solutions for comparison
    #     self.U_exact.interpolate(as_vector((self.exact_Er(self.x[0], self.Tmax), 
    #                                         self.exact_F(self.x[0], self.Tmax))))
    #     Er_exact = self.U_exact.sub(0)
    #     F_exact = self.U_exact.sub(1)
        
    #     # Plot Er(x)
    #     plt.figure(figsize=(8, 5))
    #     fplt.plot(Er_func, label="CG $E_r$", linewidth=2)
    #     fplt.plot(Er_exact, label="Exact $E_r$", linewidth=2)
    #     plt.xlabel("x")
    #     plt.ylabel(r"$E_r(x)$")
    #     plt.title(f"$E_r$ at t = {self.Tmax:.4f}")
    #     plt.legend()
    #     plt.grid(True)
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(plot_dir, f"Er_t_{self.Tmax:.4f}.png"))
    #     plt.close()
        
    #     # Plot F(x)
    #     plt.figure(figsize=(8, 5))
    #     fplt.plot(F_func, label="CG $F$", linewidth=2)
    #     fplt.plot(F_exact, label="Exact $F$", linewidth=2)
    #     plt.xlabel("x")
    #     plt.ylabel(r"$F(x)$")
    #     plt.title(f"$F$ at t = {self.Tmax:.4f}")
    #     plt.legend()
    #     plt.grid(True)
    #     plt.tight_layout()
    #     plt.savefig(os.path.join(plot_dir, f"F_t_{self.Tmax:.4f}.png"))
    #     plt.close()
        
    #     print(f"Plots saved to {plot_dir}/")

    def plot(self, num_plot_points=100):
        """
        Plot numerical solutions for Er(x) and F(x).
        """
        plot_dir = "Plots"
        os.makedirs(plot_dir, exist_ok=True)
        
        # Extract Er and F from vector function
        Er_func = self.U.sub(0)
        F_func = self.U.sub(1)
        
        # Exact solutions for comparison
        self.U_exact.interpolate(as_vector((self.exact_Er(self.x[0], self.Tmax), 
                                            self.exact_F(self.x[0], self.Tmax))))
        Er_exact = self.U_exact.sub(0)
        F_exact = self.U_exact.sub(1)
        
        # Plot approximated Er(x)
        plt.figure(figsize=(8, 5))
        fplt.plot(Er_func, label="CG $E_r$", linewidth=2, color='blue')
        fplt.plot(Er_exact, label="Exact $E_r$", linewidth=2, color='red')
        plt.xlabel("x")
        plt.ylabel(r"$E_r(x)$")
        plt.title(f"$E_r$ at t = {self.Tmax:.4f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"Er_t_{self.Tmax:.4f}.png"))
        plt.close()
        # Plot exact Er(x)
        plt.figure(figsize=(8, 5))
        fplt.plot(Er_exact, label="Exact $E_r$", linewidth=2, color='red')
        plt.xlabel("x")
        plt.ylabel(r"$E_r(x)$")
        plt.title(f"$E_r$ at t = {self.Tmax:.4f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"Exact_Er_t_{self.Tmax:.4f}.png"))
        plt.close()
        # Plot F(x)
        plt.figure(figsize=(8, 5))
        fplt.plot(F_func, label="CG $F$", linewidth=2, color='blue')
        fplt.plot(F_exact, label="Exact $F$", linewidth=2, color='red')
        plt.xlabel("x")
        plt.ylabel(r"$F(x)$")
        plt.title(f"$F$ at t = {self.Tmax:.4f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"F_t_{self.Tmax:.4f}.png"))
        plt.close()
        # Plot exact_F(x)
        plt.figure(figsize=(8, 5))
        fplt.plot(F_exact, label="Exact $F$", linewidth=2, color='red')
        plt.xlabel("x")
        plt.ylabel(r"$F(x)$")
        plt.title(f"$F$ at t = {self.Tmax:.4f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"Exact_F_t_{self.Tmax:.4f}.png"))
        plt.close()
        
        print(f"Plots saved to {plot_dir}/")