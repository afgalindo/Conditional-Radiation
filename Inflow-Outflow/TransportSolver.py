from operator import itemgetter
from firedrake import *
from firedrake.petsc import PETSc
import numpy as np
import matplotlib.pyplot as plt
from math import pi
from time import ctime
import os

class TransportSolver:
    def __init__(self, mesh_params, fem_params, quad_params, time_params, problem_params,
                 exact_I,
                 initial_rho_fn, exact_rho_fn,
                 initial_Er, exact_Er,
                 initial_F, exact_F, initial_T):

        self.mesh_params = mesh_params
        self.fem_params = fem_params
        self.quad_params = quad_params
        self.time_params = time_params
        self.problem_params = problem_params
        self.initial_rho_fn = initial_rho_fn
        self.exact_rho_fn = exact_rho_fn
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

        fe                             = FiniteElement("DG", "interval", self.degree, variant=self.DGtype)
        self.V                         = FunctionSpace(self.mesh, fe)

        self.mu_vals, self.w_vals      = np.polynomial.legendre.leggauss(self.N)
        self.mu                        = [Constant(mui) for mui in self.mu_vals]
        self.w                         = [Constant(wi) for wi in self.w_vals]
        self.eps_inv                   = Constant(1.0 / self.epsilon)

        self.dt                        = self.CFL * self.h / (2.0 * (self.degree + 1) + 1)
        self.dtc                       = Constant(self.dt)
        # This needs to be changed to a variable sigma and CV, here just for testing purposes
        #self.sigma                     = 0.0
        #self.C_v                       = 10.0**6
        # Initialize fields
        #rho is the conditional distribution function
        self.rho       = [Function(self.V).interpolate(self.initial_rho_fn(self.x[0], self.mu[i])) for i in range(self.N)]
        self.rho_trial = [TrialFunction(self.V) for _ in range(self.N)]
        self.rho_np1   = [Function(self.V) for _ in range(self.N)]
        self.rho_prev  = [Function(self.V) for _ in range(self.N)]
        self.dLrho     = [Function(self.V) for _ in range(self.N)]
        self.phi       = [TestFunction(self.V) for _ in range(self.N)]
        self.mu_n      = [0.5 * (dot(self.mu[i], self.n) + abs(dot(self.mu[i], self.n))) for i in range(self.N)]
        #Eddington factor is the closure of the system
        self.Edd       = Function(self.V)#sum(self.mu[i]**2*self.w[i]*self.rho[i] for i in range(self.N))# 
        #self.Edd       = Function(self.V).interpolate(1.0/3.0) # for testing purposes
        self.wave_speed = conditional(self.Edd('+')>self.Edd('-'),sqrt(self.Edd('+')),sqrt(self.Edd('-'))) # maximum wave speed for the (Er,F) system
        #self.wave_speed = Constant((1.0/3.0)**(0.5)) # for testing purposes
        # For computing the discrete gradients we will need:
        self.un        = 0.5*(self.n + abs(self.n))  # To assist computation of the upwind flux for the discrete gradient.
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
        self.grad_Er = Function(self.V)  # Gradient of Er
        self.grad_F  = Function(self.V)  # Gradient of F
        self.grad_Edd = Function(self.V)  # Gradient of Eddington factor
                ########################
        # Boundary conditions #
        # placehlder #
        ########################
        self.E_in = Constant(1.0)
        self.F_in = Constant(0.0)
        self.E_out= Constant(1.0)
        self.F_out= Constant(0.0)
        self.Edd_in= Constant(1.0/3.0)
        self.Edd_out=Constant(1.0/3.0)
        self.rho_in = [ Constant(0.5) for _ in range(self.N)] #placeholder
        self.rho_out= [ Constant(0.5) for _ in range(self.N)] #placeholder
        ########################
        # For the termal variable
        #self.T        = Function(self.V).interpolate(self.initial_T(self.x[0]))
        #self.T_trial  = TrialFunction(self.V)
        #self.T_np1, self.T_prev, self.dLT = Function(self.V), Function(self.V), Function(self.V)
        #self.varphi   = TestFunction(self.V)
        #Matrices to ensure invariant preservation.
        self.Proj = np.zeros((self.N,self.N))
        self.Initialize_Projection_Matrix() 
        #Initialize variatinal problems
        self.update_RHS()
        self.setup_variational_problem_rho()
        self.setup_variational_problem_Er_F()
        #self.setup_variational_problem_T()
        #To test the invariants:
        self.zero_moment_rho  = Function(self.V).assign(0.0) # Will contain the zero moment.
        self.first_moment_rho = Function(self.V).assign(0.0) # Will contain the first moment. 


    #################################################################
    def compute_eddington_factor(self, rho_):
        """
        Compute the Eddington factor for the given function rho_
        """ 
        eddington = Function(self.V).assign(0.0)
        
        for i in range(self.N):
            eddington += self.mu[i]*self.mu[i]*rho_[i] * self.w[i]
        
        return eddington
    ##################################################################
    def compute_discrete_gradient(self,f,f_in):
        """ Compute the discrete gradient of a function f in the DG space.
        """
        #Note I am using the upwind flux, this may have to be changed 
        # depending on the BOudary condtions.
        grad_f = Function(self.V)
        partial_f_trial = TrialFunction(self.V)
        phi = TestFunction(self.V)

        RHS_grad = ((phi("+") - phi("-")) *(self.un("+") * f("+") - self.un("-") * f("-"))) * dS \
            - (f * grad(phi)[0]) * dx \
                - (f_in * phi) * ds(1) \
                    + (f * phi) * ds(2)  
        L_grad = LinearVariationalProblem(phi * partial_f_trial * dx, RHS_grad, grad_f)
        grad_f_solver = LinearVariationalSolver(L_grad)
        grad_f_solver.solve()
        return grad_f
    #####################################################################
    def Initialize_Projection_Matrix(self):
        #Computes the projection matrix to the kernel of a matrix. To be used to enforce conservation.
        Omega_inv=np.diag(1.0/self.w_vals)
        C    =np.zeros((2,self.N))
        #----------------------------------------------------
        # Fill C
        #----------------------------------------------------
        C[0,:]=self.w_vals
        C[1,:]=self.w_vals*self.mu
        I     =np.eye(self.N)
        #=----------------------------------------------------
        self.Proj=I-Omega_inv @ (C.T @ ((np.linalg.inv(C @ Omega_inv @ C.T))@ C))
    #------------------------------------------------------------------
    # Projects to the kernel of a matrix to be used to enforce 
    # conservation.
    #------------------------------------------------------------------
    def Correct_residual_rho(self,rho_):
        new_rho_ = [Function(self.V).assign(0.0) for _ in range(self.N)]

        for i in range(self.N):
            for j in range(self.N):
                new_rho_[i]+=self.Proj[i][j]*rho_[j]
        
        return new_rho_

    
    
    ##################################################################
    def setup_variational_problem_rho(self):
        """ Set up the variational problem for the transport equation.
        """
        #self.RHS_rho = [self.eps_inv * ((self.mu[i] * self.rho[i] * grad(self.phi[i])[0]+ self.rho[i]/self.Er * (self.grad_F - self.mu[i]*self.grad_Er) * self.phi[i]+ 1.5*self.mu[i] * ( self.grad_Edd+ self.Edd*self.grad_Er/self.Er- self.mu[i]*self.grad_F/self.Er ) * self.phi[i]+self.sigma/self.Er*(self.T**4)*(0.5-self.rho[i])*self.phi[i])*dx- ( (self.phi[i]("+") - self.phi[i]("-"))* ( self.mu_n[i]("+")*self.rho[i]("+") - self.mu_n[i]("-")*self.rho[i]("-") )) * dS) for i in range(self.N)]
        self.RHS_rho = [self.eps_inv * ((self.mu[i] * self.rho[i] * grad(self.phi[i])[0]+ self.rho[i]/self.Er * (self.grad_F - self.mu[i]*self.grad_Er) * self.phi[i]+ 1.5*self.mu[i] * ( self.grad_Edd+ self.Edd*self.grad_Er/self.Er- self.mu[i]*self.grad_F/self.Er ) * self.phi[i])*dx- 
                                        ( (self.phi[i]("+") - self.phi[i]("-"))* ( self.mu_n[i]("+")*self.rho[i]("+") - self.mu_n[i]("-")*self.rho[i]("-") )) * dS
                                        - conditional(dot(self.mu[i],self.n) < 0, self.phi[i]*dot(self.mu[i],self.n)*self.rho_in[i], 0.0)*ds-conditional(dot(self.mu[i],self.n) > 0, self.phi[i]*dot(self.mu[i],self.n)*self.rho_out[i], 0.0)*ds) for i in range(self.N)]
        
        self.L_rho = [LinearVariationalProblem(self.phi[i] * self.rho_trial[i] * dx,self.RHS_rho[i], self.dLrho[i]) for i in range(self.N)]
        self.rho_solver = [LinearVariationalSolver(self.L_rho[i]) for i in range(self.N)]
    ################################################################
    def setup_variational_problem_Er_F(self):
        # set up for Er and F
        #self.RHS_Er = self.eps_inv*(self.F*grad(self.tau)[0]*dx+((0.5*(self.F('+')+self.F('-'))-0.5*self.wave_speed*(self.Er('+')*self.n('+')+self.Er('-')*self.n('-')))*(self.tau('+')*self.n('+')+self.tau('-')*self.n('-')))*dS)+(self.eps_inv**2*self.sigma*(self.T**4-self.Er)*self.tau)*dx
        self.RHS_Er = self.eps_inv*(self.F*grad(self.tau)[0]*dx+((0.5*(self.F('+')+self.F('-')) \
                        -0.5*self.wave_speed*(self.Er('+')*self.n('+')+self.Er('-')*self.n('-')))*(self.tau('+')*self.n('+')+self.tau('-')*self.n('-')))*dS\
                        -(0.5*(self.F_in+self.F-(self.Er-self.E_in)/sqrt(3.0)))*self.tau*ds(1)+(0.5*(self.F+self.F_out-(self.E_out-self.Er)/sqrt(3.0)))*self.tau*ds(2))  # Placeholder for boundary conditions
        self.L_Er = LinearVariationalProblem(self.tau*self.Er_trial*dx, self.RHS_Er, self.dLEr)

        # Right Hand Side and Linear Variational Problem for F
        
        self.RHS_F = self.eps_inv*((self.Edd*self.Er*grad(self.theta)[0]*dx+((0.5*(self.Edd('+')*self.Er('+')+self.Edd('-')*self.Er('-'))-0.5*self.wave_speed*(self.F('+')*self.n('+')+self.F('-')*self.n('-')))*(self.theta('+')*self.n('+')+self.theta('-')*self.n('-')))*dS)\
                        -(0.5*(self.Edd_in*self.E_in+self.Edd*self.Er-(self.F-self.F_in)/sqrt(3.0)))*self.theta*ds(1)+(0.5*(self.Edd*self.Er+self.Edd_out*self.E_out-(self.F_out-self.F)/sqrt(3.0)))*self.theta*ds(2)) 
        
        self.L_F = LinearVariationalProblem(self.theta*self.F_trial*dx, self.RHS_F, self.dLF)
        
        self.Er_solver = LinearVariationalSolver(self.L_Er)
        self.F_solver  = LinearVariationalSolver(self.L_F)
    ################################################################
    #def setup_variational_problem_T(self):
    #    #set up RHS
    #    self.RHS_T = (self.eps_inv**2)*self.sigma*(self.Er-self.T**4)*(self.varphi)*dx
    #    self.L_T = LinearVariationalProblem(self.varphi*self.C_v*self.T_trial*dx,self.RHS_T,self.dLT)
    #    self.T_solver = LinearVariationalSolver(self.L_T)
    ###################################################################
    def update_RHS(self):
        self.Edd.assign(self.compute_eddington_factor(self.rho))
        self.grad_Er.assign(self.compute_discrete_gradient(self.Er,self.E_in))
        self.grad_F.assign(self.compute_discrete_gradient(self.F,self.F_in))
        self.grad_Edd.assign(self.compute_discrete_gradient(self.Edd,self.Edd_in))
    ###################################################################
    def run(self, rk_order=3):
        #self.setup_variational_problem()
        t = 0
        count = 0
        verbosefreq = 10
        print_ = PETSc.Sys.Print

        if rk_order == 3:
             rk_coeff = [(1/6., 1/6., 2/3.), (0., 1., 1/2.)]
        elif rk_order == 4:
             rk_coeff = [(1/6., 1/3., 1./3., 1/6.), (0, 0.5, 0.5, 1.)]
        else:
            raise ValueError("Unsupported RK order")

        while t < self.Tmax:
            if (count % verbosefreq) == 0:
                print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")

            if t + self.dt > self.Tmax:
                self.dtc.assign(self.Tmax - t)

            #Forward Euler step
            #self.update_RHS()
            #self.setup_variational_problem_rho()
            #self.setup_variational_problem_Er_F()
            # for i in range(self.N):
            #     self.rho_solver[i].solve()
            # # Correction step
            # self.dLrho=self.Correct_residual_rho(self.dLrho)
            # # Time evol
            # for i in range(self.N):
            #     self.rho_np1[i]=self.rho[i]+self.dtc*self.dLrho[i]
            # self.Er_solver.solve()
            # self.Er_np1=self.Er+ self.dtc * self.dLEr
            # self.F_solver.solve()
            # self.F_np1=self.F+self.dtc * self.dLF
            # for i in range(self.N):
            
            #Save current solution
            for i in range(self.N):
                self.rho_np1[i].assign(self.rho[i])
                self.rho_prev[i].assign(self.rho[i])
            
            self.Er_prev.assign(self.Er)
            self.Er_np1.assign(self.Er)

            self.F_prev.assign(self.F)
            self.F_np1.assign(self.F)

            #self.T_prev.assign(self.T)
            #self.T_np1.assign(self.T)
            
            for k in range(len(rk_coeff[0])):
                
                #Stage Value: Set to previous   
                for i in range(self.N):
                    self.rho[i].assign(self.rho_prev[i])

                self.Er.assign(self.Er_prev)
                self.F.assign(self.F_prev)
                #self.T.assign(self.T_prev)

                # Increment stage values
                if k > 0:
                    for i in range(self.N):
                        self.rho[i] += rk_coeff[1][k] * self.dt * self.dLrho[i]
                    self.Er+= rk_coeff[1][k] * self.dt * self.dLEr
                    self.F += rk_coeff[1][k] * self.dt * self.dLF
                    #self.T += rk_coeff[1][k] * self.dt * self.dLT
                # Recompute residuals
                self.update_RHS()
                self.setup_variational_problem_rho()
                self.setup_variational_problem_Er_F()
                #self.setup_variational_problem_T()

                for i in range(self.N):
                    self.rho_solver[i].solve()
                    
                self.dLrho=self.Correct_residual_rho(self.dLrho) #Invariant preservation step.

                for i in range(self.N):
                    self.rho_np1[i] += rk_coeff[0][k]* self.dt* self.dLrho[i]

                self.Er_solver.solve()
                self.Er_np1+=rk_coeff[0][k]* self.dt* self.dLEr
                
                self.F_solver.solve()
                self.F_np1+=rk_coeff[0][k]* self.dt* self.dLF

               # self.T_solver.solve()
               # self.T_np1+=rk_coeff[0][k]* self.dt* self.dLT

            for i in range(self.N):
                 self.rho[i].assign(self.rho_np1[i])
            self.Er.assign(self.Er_np1)
            self.F.assign(self.F_np1)
            #self.T.assign(self.T_np1)
            t += float(self.dtc)
            count += 1
            self.update_RHS()
        
        for i in range(self.N):
            self.zero_moment_rho  += self.rho[i] * self.w[i]
            self.first_moment_rho += self.mu[i]*self.rho[i] * self.w[i]            
        
        print_(f"Finished at t = {t:.4f}")
    ###################################################################


    def plot(self, num_plot_points=100):
        """
        Plot numerical and exact solutions for ρ(x, μ), Er(x), and F(x).
        """
        # Create directory "Plots" if it doesn't exist
        plot_dir = "Plots"
        os.makedirs(plot_dir, exist_ok=True)

        x_vals = np.linspace(self.left, self.right, num_plot_points)

        # Plot rho(x, mu) for each mu value
        for i in range(self.N):
            #exact_vals = np.array([self.exact_rho_fn(x, self.mu_vals[i], self.Tmax) for x in x_vals])
            numerical_vals = np.array([self.rho[i].at(xi) for xi in x_vals])

            plt.figure(figsize=(8, 5))
            plt.plot(x_vals, numerical_vals, label=f"DG (μ = {self.mu_vals[i]:.3f})", linewidth=2)
            #plt.plot(x_vals, exact_vals, label="Exact", linestyle='--', linewidth=2)
            plt.xlabel("x") 
            plt.ylabel(r"$\rho(x, \mu)$")
            plt.title(rf"$\mu = {self.mu_vals[i]:.3f}$, t = {self.Tmax:.4f}")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, f"rho_vs_exact_mu_{i}_t_{self.Tmax:.4f}.png"))
            plt.close()

        # Plot Er(x)
        #exact_Er_vals = np.array([self.exact_Er(x, self.Tmax) for x in x_vals])
        numerical_Er_vals = np.array([self.Er.at(xi) for xi in x_vals])

        plt.figure(figsize=(8, 5))
        plt.plot(x_vals, numerical_Er_vals, label="DG $E_r$", linewidth=2)
        #plt.plot(x_vals, exact_Er_vals, label="Exact $E_r$", linestyle='--', linewidth=2)
        plt.xlabel("x")
        plt.ylabel(r"$E_r(x)$")
        plt.title(f"$E_r$ at t = {self.Tmax:.4f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"Er_vs_exact_t_{self.Tmax:.4f}.png"))
        plt.close()

        # Plot F(x)
        #exact_F_vals = np.array([self.exact_F(x, self.Tmax) for x in x_vals])
        numerical_F_vals = np.array([self.F.at(xi) for xi in x_vals])

        plt.figure(figsize=(8, 5))
        plt.plot(x_vals, numerical_F_vals, label="DG $F$", linewidth=2)
        #plt.plot(x_vals, exact_F_vals, label="Exact $F$", linestyle='--', linewidth=2)
        plt.xlabel("x")
        plt.ylabel(r"$F(x)$")
        plt.title(f"$F$ at t = {self.Tmax:.4f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"F_vs_exact_t_{self.Tmax:.4f}.png"))
        plt.close()

        # Plot T(x)
        # numerical_T_vals = np.array([self.T.at(xi) for xi in x_vals])

        # plt.figure(figsize=(8, 5))
        # plt.plot(x_vals, numerical_T_vals, label="DG $T$", linewidth=2)
        # #plt.plot(x_vals, exact_F_vals, label="Exact $F$", linestyle='--', linewidth=2)
        # plt.xlabel("x")
        # plt.ylabel(r"$T(x)$")
        # plt.title(f"$T$ at t = {self.Tmax:.4f}")
        # plt.legend()
        # plt.grid(True)
        # plt.tight_layout()
        # plt.savefig(os.path.join(plot_dir, f"T_vs_exact_t_{self.Tmax:.4f}.png"))
        # plt.close()
        # Plot invariants 
        zero_moment_vals = np.array([self.zero_moment_rho.at(xi) for xi in x_vals])
        plt.figure(figsize=(8, 5))
        plt.plot(x_vals, zero_moment_vals, linewidth=2)
        plt.xlabel("x")
        plt.title(f"zero moment at t = {self.Tmax:.4f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"Zero_moment_{self.Tmax:.4f}.png"))
        plt.close()

        # Plot invariants 
        first_moment_vals = np.array([self.first_moment_rho.at(xi) for xi in x_vals])
        plt.figure(figsize=(8, 5))
        plt.plot(x_vals, first_moment_vals, linewidth=2)
        plt.xlabel("x")
        plt.title(f"first moment at t = {self.Tmax:.4f}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"First_moment_{self.Tmax:.4f}.png"))
        plt.close()

        #Plot test 

        # Test_values  =np.array([(self.Er.at(xi))**(0.25) for xi in x_vals])
        # Exact_values =np.array([ self.T.at(xi) for xi in x_vals])
        # plt.figure(figsize=(8, 5))
        # plt.plot(x_vals, Test_values,  label="DG $E_r^(1/4)$", linewidth=2)
        # plt.plot(x_vals, Exact_values, label="Ideal",linestyle='--', linewidth=2)
        # plt.xlabel("x")
        # plt.ylabel(r"$E_r(x)^(0.25)$")
        # plt.title(f"Test at t = {self.Tmax:.4f}")
        # plt.legend()
        # plt.grid(True)
        # plt.tight_layout()
        # plt.savefig(os.path.join(plot_dir, f"Test_at_t_{self.Tmax:.4f}.png"))
        # plt.close()

        
        # #Plot test 

        # Eddington_values  =np.array([self.Edd.at(xi) for xi in x_vals])
        # #Exact_values =np.array([ 1.0 for xi in x_vals])
        # plt.figure(figsize=(8, 5))
        # plt.plot(x_vals, Eddington_values,  label="DG Eddington", linewidth=2)
        # plt.xlabel("x")
        # plt.ylabel(r"$E_r(x)^(0.25)$")
        # plt.title(f"Eddington at t = {self.Tmax:.4f}")
        # plt.legend()
        # plt.grid(True)
        # plt.tight_layout()
        # plt.savefig(os.path.join(plot_dir, f"Eddington_at_t_{self.Tmax:.4f}.png"))
        # plt.close()