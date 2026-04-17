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

		#self.mesh                      = IntervalMesh(self.Nx, self.left, self.right)
		self.mesh                      = PeriodicIntervalMesh(self.Nx, self.Lx)
		self.x                         = SpatialCoordinate(self.mesh)
		self.n_                        = FacetNormal(self.mesh)
		self.n                         = self.n_[0]          

		fe                             = FiniteElement("DG", "interval", self.degree, variant=self.DGtype)
		#self.V                         = FunctionSpace(self.mesh, fe)
		self.V                         = FunctionSpace(self.mesh, "DG",self.degree)
		#self.W                         = VectorFunctionSpace(self.mesh, "CG", 1, dim=2)

		self.mu_vals, self.w_vals      = np.polynomial.legendre.leggauss(self.N)
		self.pos_mu_idx                = [i for i in range(self.N) if (self.mu_vals[i] >= 0.0)]
		self.neg_mu_idx                = [i for i in range(self.N) if self.mu_vals[i] < 0.0]                     
		self.mu                        = [Constant(mui) for mui in self.mu_vals]
		#self.su                        = [Constant(np.sign(mui)) for mui in self.mu_vals]
		self.w                         = [Constant(wi) for wi in self.w_vals]
		self.eps_inv                   = Constant(1.0 / self.epsilon)

		self.dt                        = self.CFL * self.h/200.0  
		self.dtc                       = Constant(self.dt)
		# This needs to be changed to a variable sigma and CV, here just for testing purposes
		self.C_v                       = 296.30
		# Initialize fields
		#rho is the conditional distribution function
		self.rho       = [Function(self.V).interpolate(self.initial_rho(self.x[0], self.mu[i])) for i in range(self.N)]
		self.rho_trial = [TrialFunction(self.V) for _ in range(self.N)]
		self.rho_np1   = [Function(self.V) for _ in range(self.N)]
		self.rho_prev  = [Function(self.V) for _ in range(self.N)]
		self.dLrho     = [Function(self.V) for _ in range(self.N)]
		self.phi       = [TestFunction(self.V) for _ in range(self.N)]
		self.mu_n      = [0.5 * (dot(self.mu[i], self.n) + abs(dot(self.mu[i], self.n))) for i in range(self.N)]
		#self.su_n      = [0.5 * (dot(self.su[i], self.n) + abs(dot(self.su[i], self.n))) for i in range(self.N)]   
		#Eddington factor is the closure of the system
		self.Edd       = Function(self.V).interpolate(1.0/3.0)
		self.wave_speed = conditional(self.Edd('+')>self.Edd('-'),sqrt(self.Edd('+')),sqrt(self.Edd('-'))) # maximum wave speed for the (Er,F) system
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
		########################
		# Boundary conditions #
		# placehlder #
		########################
		self.T_in          = Constant(1.0)
		self.T_out         = Constant(1.6667*10.0**(-4.0))
		self.E_out         = Constant(0.5)
		self.W_interior    = 0.5*(self.F-(1/sqrt(3.0))*self.Er) # Just a placeholder, this should be a function of T and maybe x.
		self.E_in          = (2*sqrt(3.0)-3.0)*(self.T_in**4.0-4.0*self.W_interior)
		self.F_in          = (2*sqrt(3.0)-3.0)*((1.0/sqrt(3.0))*self.T_in**4.0+2.0*self.W_interior)
		self.F_out         = Constant(0.0)
		self.Edd_in        = Constant(1.0/3.0)#Constant(0.0) 
		self.Edd_out       = Constant(1.0/3.0)#Constant(0.0) 
		self.wave_speed_in = Constant(sqrt(1.0/3.0))##Constant(0.0)
		self.wave_speed_out= Constant(sqrt(1.0/3.0))##Constant(0.0)
		self.rho_in  = [ Constant(0.0) for _ in range(self.N)] 
		self.rho_out = [ Constant(0.0) for _ in range(self.N)] 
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
		# For the termal variable
		self.T        = Function(self.V).interpolate(self.initial_T(self.x[0]))
		self.T_trial  = TrialFunction(self.V)
		self.T_np1, self.T_prev, self.dLT = Function(self.V), Function(self.V), Function(self.V)
		self.varphi   = TestFunction(self.V)
		##########################
		self.sigma=1.0#1.0/self.T**(3.0) # Cross section.
		#Matrices to ensure invariant preservation.
		self.Proj = np.zeros((self.N,self.N))
		self.Initialize_Projection_Matrix() 
		#To test the invariants:
		self.zero_moment_rho  = Function(self.V).assign(0.0) # Will contain the zero moment.
		self.first_moment_rho = Function(self.V).assign(0.0) # Will contain the first moment. 


	#################################################################
	def compute_eddington_factor(self, rho_):
		"""
		Compute the Eddington factor for the given function rho_
		""" 
		eddington     = Function(self.V).assign(0.0)
		for i in range(self.N):
			eddington += self.mu[i]*self.mu[i]*rho_[i] * self.w[i]

		return eddington
	#################################################################
	def compute_inflow_value_eddington(self,t):
		"""
		Compute the inflow value of the Eddington factor for the given function rho_
		i.e Just adding the values where mu<0 at time $t$.
		""" 
		inflow_eddington = 0.0 # Just acummulates over the negative mu values.
		
		for i in range(self.N):
			if (self.mu_vals[i]<0.0):
				inflow_eddington += self.mu_vals[i]*self.mu_vals[i]*self.rho[i](self.left) * self.w_vals[i]
			else:
				inflow_eddington += self.mu_vals[i]*self.mu_vals[i]*self.exact_rho(self.left, self.mu_vals[i],t)*self.w_vals[i]
		inflow_eddington = Constant(inflow_eddington)
		return inflow_eddington
	#################################################################
	def compute_outflow_value_eddington(self,t):
		"""
		Compute the outflow value of the Eddington factor for the given function rho_
		i.e Just adding the values where mu>0 at time $t$.
		""" 
		outflow_eddington = 0.0 # Just acummulates over the positive mu values.
		
		for i in range(self.N):
			if (self.mu_vals[i]>0.0):
				outflow_eddington += self.mu_vals[i]*self.mu_vals[i]*self.rho[i](self.right) * self.w_vals[i]
			else:
				outflow_eddington += self.mu_vals[i]*self.mu_vals[i]*self.exact_rho(self.right, self.mu_vals[i],t)*self.w_vals[i]
		outflow_eddington = Constant(outflow_eddington)
		return outflow_eddington
	 ##################################################################
	def compute_discrete_gradient(self,f,f_in):
		""" Compute the discrete gradient of a function f in the DG space.
		"""
		#Note I am using the upwind flux, this may have to be changed 
		# depending on the BOudary condtions.
		grad_f = Function(self.V)
		partial_f_trial = TrialFunction(self.V)
		phi = TestFunction(self.V)
		f_in = Constant(f_in)

		RHS_grad = ((phi("+") - phi("-")) *(self.un("+") * f("+") - self.un("-") * f("-"))) * dS - (f * grad(phi)[0]) * dx + (f * phi) * ds(2) - (f_in * phi) * ds(1) 
		L_grad = LinearVariationalProblem(phi * partial_f_trial * dx, RHS_grad, grad_f)
		grad_f_solver = LinearVariationalSolver(L_grad)
		grad_f_solver.solve()
		return grad_f
	
	def compute_discrete_gradient_periodic(self,f):
		""" Compute the discrete gradient of a function f in the DG space.
		"""
		#Note I am using the upwind flux, this may have to be changed 
		# depending on the BOudary condtions.
		grad_f = Function(self.V)
		partial_f_trial = TrialFunction(self.V)
		phi = TestFunction(self.V)
		#f_in = Constant(f_in)

		RHS_grad = ((phi("+") - phi("-")) *(self.un("+") * f("+") - self.un("-") * f("-"))) * dS - (f * grad(phi)[0]) * dx  
		L_grad = LinearVariationalProblem(phi * partial_f_trial * dx, RHS_grad, grad_f)
		grad_f_solver = LinearVariationalSolver(L_grad)
		grad_f_solver.solve()
		return grad_f
	####################################################################
	def compute_gradient_rho(self, rho_, mu_, rho_bv):
		grad_rho       = Function(self.V)
		grad_rho_trial = TrialFunction(self.V)
		phi            = TestFunction(self.V)
		rho_bv         = Constant(rho_bv)
		sign_mu        = Constant(np.sign(mu_))
		sn             = 0.5 * (dot(sign_mu, self.n) + abs(dot(sign_mu, self.n)))  

		# Volume term 
		RHS_grad = - (rho_ * grad(phi)[0]) * dx
		# Interior surface term
		RHS_grad += sign_mu*((phi("+") - phi("-")) *(sn("+") * rho_("+") - sn("-") * rho_("-"))) * dS
		# Boundary terms
		if (mu_ >= 0.0): 
			# Inflow boundary
			RHS_grad += rho_*phi*ds(2) - rho_bv*phi*ds(1)
		else:
			# Outflow boundary
			RHS_grad += rho_bv*phi*ds(2) - rho_*phi*ds(1)
		
		L_grad = LinearVariationalProblem(phi * grad_rho_trial * dx, RHS_grad, grad_rho)
		grad_rho_solver = LinearVariationalSolver(L_grad)
		grad_rho_solver.solve()

		return grad_rho

	#####################################################################  
	def compute_grad_Eddington(self, rho_):
		eddington_grad = Function(self.V).assign(0.0)
		for i in range(self.N):     
			boundary_value = 0.0
			if (self.mu_vals[i]>= 0.0):
				boundary_value = self.rho_in[i]
			else: 
				boundary_value = self.rho_out[i]

			eddington_grad += self.mu[i]*self.mu[i]*self.compute_gradient_rho(rho_[i], self.mu_vals[i], boundary_value) * self.w[i]
		return eddington_grad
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
		# Volume and interior surface terms of the Right Hand Side
		self.RHS_rho = [(self.mu[i] * self.rho[i] * grad(self.phi[i])[0])*dx
						-( (self.phi[i]("+") - self.phi[i]("-"))* ( self.mu_n[i]("+")*self.rho[i]("+") - self.mu_n[i]("-")*self.rho[i]("-") )) * dS 
						for i in range(self.N)]
		# Boundary terms of the Right Hand Side
		# Inflow boundary
		#for i in self.pos_mu_idx:
		#    self.RHS_rho[i] += -self.mu[i]*self.rho[i]*self.phi[i]*ds(2) + self.mu[i]*self.rho_in[i]*self.phi[i]*ds(1)
		# Outflow boundary
		#for i in self.neg_mu_idx:
		#    self.RHS_rho[i] += -self.mu[i]*self.rho_out[i]*self.phi[i]*ds(2) + self.mu[i]*self.rho[i]*self.phi[i]*ds(1)
		# Source terms 
		#for i in range(self.N):
		#   q1 = self.compute_discrete_gradient_periodic(self.F-self.mu[i]*self.Er) #Periodic case
		#   q2 = self.compute_discrete_gradient_periodic(self.Edd*self.Er-self.mu[i]*self.F) #Periodic case
		#   q3 = self.sigma*(self.rho[i]-0.5)*self.T**4
		#   self.RHS_rho[i] += (1/self.Er)*(self.rho[i]*q1+1.5*self.mu[i]*q2+self.eps_inv*q3)*self.phi[i]*dx            #Periodic case
		#    q1 = self.compute_discrete_gradient(self.F-self.mu[i]*self.Er,self.F_in - self.mu[i]*self.E_in)
		#    q2 = self.compute_discrete_gradient(self.Edd*self.Er-self.mu[i]*self.F, self.Edd_in*self.E_in - self.mu[i]*self.F_in)
		#    self.RHS_rho[i] += (1/self.Er)*(self.rho[i]*q1+1.5*self.mu[i]*q2)*self.phi[i]*dx
 
			
		# Scale right hand side by 1/epsilon
		self.RHS_rho = [self.eps_inv * self.RHS_rho[i] for i in range(self.N)] 
		self.L_rho = [LinearVariationalProblem(self.phi[i] * self.rho_trial[i] * dx,self.RHS_rho[i], self.dLrho[i]) for i in range(self.N)]
		self.rho_solver = [LinearVariationalSolver(self.L_rho[i]) for i in range(self.N)]
	################################################################
	def setup_variational_problem_Er_F(self):
		# set up for Er and F
		# Volume term 
		self.RHS_Er = self.F*grad(self.tau)[0]*dx
		# Surface term 
		self.RHS_Er -= 2.0*(avg(self.F)-0.5*self.wave_speed*jump(self.Er,self.n))*jump(self.tau,self.n)*dS
		self.RHS_Er += self.eps_inv*self.sigma*(self.T**4-self.Er)*self.tau*dx 
		# Boundary terms of the Right Hand Side for Er
		#self.RHS_Er += (0.5*(self.F_in+self.F-self.wave_speed_in*(self.Er-self.E_in)))*self.tau*ds(1)
		#self.RHS_Er += 0.5*((self.F+self.F_in)-self.wave_speed_in*(self.Er-self.E_in))*self.tau*ds(1)-0.5*((self.F_out+self.F)-self.wave_speed_out*(self.E_out - self.Er))*self.tau*ds(2)
		# Scale right hand side by 1/epsilon
		self.RHS_Er = self.eps_inv * self.RHS_Er
		# Source only for testing purposes
		#self.RHS_Er += self.source_Er * self.tau * dx
		self.L_Er = LinearVariationalProblem(self.tau*self.Er_trial*dx, self.RHS_Er, self.dLEr)
		# Right Hand Side and Linear Variational Problem for F
		# Volume terms
		self.RHS_F = self.Edd*self.Er*grad(self.theta)[0]*dx
		# Interior surface terms of the Right Hand Side for F
		self.RHS_F -= 2.0*(avg(self.Edd*self.Er)-0.5*self.wave_speed*jump(self.F,self.n))*jump(self.theta,self.n)*dS
		self.RHS_F -= self.eps_inv*self.sigma*self.F*self.theta*dx
		# Boundary terms of the Right Hand Side for F
		#self.RHS_F+= (0.5*(self.Edd_in*self.E_in+self.Edd*self.Er-self.wave_speed_in*(self.F-self.F_in)))*self.theta*ds(1)-(0.5*(self.Edd*self.Er+self.Edd_out*self.E_out-self.wave_speed_out*(self.F_out-self.F)))*self.theta*ds(2)
		#self.RHS_F+= (0.5*(self.Edd_in*self.E_in+self.Edd*self.Er-self.wave_speed_in*(self.F-self.F_in)))*self.theta*ds(1)
		# Add manufactyured source if needed
		# Scale right hand side by 1/epsilon
		self.RHS_F = self.eps_inv * self.RHS_F
		#self.RHS_F += self.source_F * self.theta *dx # This line for testing purposes only 
		self.L_F = LinearVariationalProblem(self.theta*self.F_trial*dx, self.RHS_F, self.dLF)
		
		self.Er_solver = LinearVariationalSolver(self.L_Er)
		self.F_solver  = LinearVariationalSolver(self.L_F)
	################################################################
	def setup_variational_problem_T(self):
		#set up RHS
		#bc_left    = DirichletBC(self.V, self.T_in, 1)
		#bc_right   = DirichletBC(self.V, self.T_out, 2)
		#self.RHS_T = (self.eps_inv**2)*(1.0/self.T**3)*(self.Er-self.T**4)*self.varphi*dx
		self.RHS_T = (self.eps_inv**2)*self.sigma*(self.Er-self.T**4)*self.varphi*dx
		self.L_T   = LinearVariationalProblem(self.varphi*self.C_v*self.T_trial*dx,self.RHS_T,self.dLT)
		self.T_solver = LinearVariationalSolver(self.L_T)
	###################################################################
	def update_RHS(self,t):
		print(f"Updating RHS at t={t:.4f}")        
		# self.source_Er.project(-2.0*cos(t)*sin(self.x[0]))
		# self.source_F.project(sin(self.x[0]-t)-(1.0/3.0)*sin(self.x[0]+t))
		#self.source_Er.project(-sin(self.x[0]+t))
		#self.source_F.project(-(1.0/3.0)*sin(self.x[0]+t))
		# Update boundary conditions
		#Inflow boundary conditions
		#self.E_in.assign(self.exact_Er(self.left,t))
		#self.F_in.assign(self.exact_F(self.left,t))
		#self.Edd_in.assign(self.compute_inflow_value_eddington(t))
		#self.wave_speed_in.assign(sqrt(self.Edd_in))
		#for i in self.pos_mu_idx:
		#    self.rho_in[i].assign(self.exact_rho(self.left,self.mu_vals[i],t))
		#Outflow boundary conditions
		
		#self.E_out.assign(self.exact_Er(self.right,t))
		#self.F_out.assign(self.exact_F(self.right,t))

		#self.Edd_out.assign(self.compute_outflow_value_eddington(t))
		#self.wave_speed_out.assign(sqrt(self.Edd_out))
		#for i in self.neg_mu_idx:
		#    self.rho_out[i].assign(self.exact_rho(self.right,self.mu_vals[i],t))   
		#############################################################
		#self.Edd.assign(self.compute_eddington_factor(self.rho))
	###################################################################
	# def run(self):
	#     t = 0
	#     count = 0
	#     verbosefreq = 10
	#     print_ = PETSc.Sys.Print
	#     #self.setup_variational_problem_rho()
	#     #self.setup_variational_problem_Er_F()
	#     #self.update_RHS(t)

	#     rk=1 #for Forward Euler, 2 for RK2
	#     ################################################################################
	#     # Forward Euler time stepping
	#     print("time step")
	#     print(self.dt)
	#     if (rk == 1):
	#         ################################################################################
	#         while t < self.Tmax:
	#             if (count % verbosefreq) == 0:
	#                 print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")

	#             if t + self.dt > self.Tmax:
	#                 self.dtc.assign(self.Tmax - t)
	#             print("pollo")
	#             print(self.dtc)
	#             # 1) Update BC and rebuild variational problems *before* solving
	#             self.update_RHS(t)
	#             self.setup_variational_problem_rho()
	#             self.setup_variational_problem_Er_F()
	#             self.setup_variational_problem_T()
	#             # 2) Forward Euler step using CURRENT RHS
	#             for i in range(self.N):
	#                 self.rho_solver[i].solve()

	#             # Correction step
	#             self.dLrho = self.Correct_residual_rho(self.dLrho)

	#             # Time advance
	#             for i in range(self.N):
	#                 self.rho_np1[i] = self.rho[i] + self.dtc * self.dLrho[i]

	#             self.Er_solver.solve()
	#             self.F_solver.solve()
	#             self.Er_np1 = self.Er + self.dtc * self.dLEr
	#             self.F_np1 = self.F + self.dtc * self.dLF

	#             self.T_solver.solve()
	#             self.T_np1 = self.T + self.dtc * self.dLT 
	#             # 3) Assign new fields
	#             for i in range(self.N):
	#                 self.rho[i].assign(self.rho_np1[i])
	#             self.Er.assign(self.Er_np1)
	#             self.F.assign(self.F_np1)
	#             self.T.assign(self.T_np1)
	#             #  4) Update time and counter
	#             t += float(self.dtc)
	#             count += 1

	#         # Final moment computation
	#         for i in range(self.N):
	#             self.zero_moment_rho  += self.rho[i] * self.w[i]
	#             self.first_moment_rho += self.mu[i] * self.rho[i] * self.w[i]
	#         # Compute L2 error with exact solution at final time
		   
	#         print_(f"Finished at t = {t:.4f}")
	#     elif (rk == 2):
	#         ###################################################################
	#         # Runge Kutta 2nd order time stepping
	#         ####################################################################
	#         while t < self.Tmax:
	#             if (count % verbosefreq) == 0:
	#                 print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")

	#             if t + self.dt > self.Tmax:
	#                 self.dtc.assign(self.Tmax - t)
				
	#             print(self.dtc)

	#             # First store current values 
	#             self.Er_n.assign(self.Er)
	#             self.F_n.assign(self.F)
	#             # Stage 1
	#             self.update_RHS(t)
	#             self.setup_variational_problem_Er_F()  
	#             #%%%%%%%%%%%%%%%%%%%%%
	#             self.Er_solver.solve()
	#             self.F_solver.solve()
	#             self.dLEr_1.assign(self.dLEr)
	#             self.dLF_1.assign(self.dLF)
	#             #%%%%%%%%%%%%%%%%%%%%%%
	#             # Midpoint update
	#             #%%%%%%%%%%%%%%%%%%%%%
	#             self.Er.assign(self.Er + 0.5*self.dtc * self.dLEr_1)
	#             self.F.assign(self.F + 0.5*self.dtc * self.dLF_1)
	#             # Stage 2
	#             self.update_RHS(t + 0.5*float(self.dtc))
	#             self.setup_variational_problem_Er_F()  
	#             self.Er_solver.solve()
	#             self.F_solver.solve()
	#             # Full step update
	#             self.Er_np1.assign(self.Er_n + self.dtc * self.dLEr)
	#             self.F_np1.assign(self.F_n + self.dtc * self.dLF)
	#             #%%%%%%%%%%%%%%%%%%%%%%
	#             self.Er.assign(self.Er_np1)
	#             self.F.assign(self.F_np1)
	#             #%%%%%%%%%%%%%%%%%%%%%%
	#             #  4) Update time and counter
	#             t += float(self.dtc)
	#             count += 1     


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
			else:
				self.dtc.assign(self.dt)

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
			#for i in range(self.N):
			#    self.rho_np1[i].assign(self.rho[i])
			#    self.rho_prev[i].assign(self.rho[i])
			
			self.Er_prev.assign(self.Er)
			self.Er_np1.assign(self.Er)

			self.F_prev.assign(self.F)
			self.F_np1.assign(self.F)

			#self.T_prev.assign(self.T)
			#self.T_np1.assign(self.T)
			
			for k in range(len(rk_coeff[0])):
				
				#Stage Value: Set to previous   
				#for i in range(self.N):
				#    self.rho[i].assign(self.rho_prev[i])

				self.Er.assign(self.Er_prev)
				self.F.assign(self.F_prev)
				#self.T.assign(self.T_prev)

				# Increment stage values
				if k > 0:
					#for i in range(self.N):
					#    self.rho[i] += rk_coeff[1][k] * self.dt * self.dLrho[i]
					self.Er+= rk_coeff[1][k] * self.dt * self.dLEr
					self.F += rk_coeff[1][k] * self.dt * self.dLF
					#self.T += rk_coeff[1][k] * self.dt * self.dLT
				# Recompute residuals
				#self.update_RHS()
				#self.setup_variational_problem_rho()
				self.setup_variational_problem_Er_F()
				#self.setup_variational_problem_T()

				#for i in range(self.N):
				#    self.rho_solver[i].solve()
					
				#self.dLrho=self.Correct_residual_rho(self.dLrho) #Invariant preservation step.

				#for i in range(self.N):
			   #     self.rho_np1[i] += rk_coeff[0][k]* self.dt* self.dLrho[i]

				self.Er_solver.solve()
				self.Er_np1+=rk_coeff[0][k]* self.dt* self.dLEr
				
				self.F_solver.solve()
				self.F_np1+=rk_coeff[0][k]* self.dt* self.dLF

				#self.T_solver.solve()
				#self.T_np1+=rk_coeff[0][k]* self.dt* self.dLT

			#for i in range(self.N):
			#     self.rho[i].assign(self.rho_np1[i])
			self.Er.assign(self.Er_np1)
			self.F.assign(self.F_np1)
			self.T.assign(self.T_np1)
			t += float(self.dtc)
			count += 1
			#self.update_RHS()
		
		#for i in range(self.N):
		#    self.zero_moment_rho  += self.rho[i] * self.w[i]
		#    self.first_moment_rho += self.mu[i]*self.rho[i] * self.w[i]            
		
		#for i in range(self.N):
		#    exact_vals = Function(self.V).project(self.exact_rho(self.x[0],self.mu_vals[i], self.Tmax))
		#    L2_error_rho = sqrt(assemble((self.rho[i] - exact_vals)**2 * dx))
		#    print_(f"L2 error rho for mu={self.mu_vals[i]:.3f} at t={self.Tmax:.4f} is {L2_error_rho:.10e}")
		#print_(f"Finished at t = {t:.4f}")
	###################################################################
	def run_test(self):
		#self.setup_variational_problem()
		t = 0
		count = 0
		verbosefreq = 10
		print_ = PETSc.Sys.Print

	   
		T_test = [self.Tmax]

		for time in T_test:
			
			while t < time:
				#if (count % verbosefreq) == 0:
				#    print_(f"Time step nr {count} at {ctime()}; t = {round(t, 7)}")

				if t + self.dt > time:
					self.dtc.assign(time - t)
				else :
					self.dtc.assign(self.dt)
				self.setup_variational_problem_Er_F()
				self.setup_variational_problem_T()
				
				self.Er_solver.solve()
				self.Er_np1= self.Er+ self.dtc * self.dLEr
				self.F_solver.solve()
				self.F_np1 = self.F + self.dtc * self.dLF
				self.T_solver.solve()
				self.T_np1 = self.T + self.dtc * self.dLT
			
				self.Er.assign(self.Er_np1)
				self.F.assign(self.F_np1)
				self.T.assign(self.T_np1)
				count += 1
				t += float(self.dtc)
			print_(f"Finished at t = {t:.4f}")
		  
			self.save_data(self.Er, "Er", time)
			self.save_data(self.T, "T", time)




	def plot(self, num_plot_points=10000):
		"""
		Plot numerical and exact solutions for ρ(x, μ), Er(x), and F(x).
		"""
		#self.update_RHS(self.Tmax)  # Ensure boundary conditions are updated for final time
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


		#Plot rho(x, mu) for each mu value
		# for i in range(self.N):
		#     exact_vals = [self.exact_rho(x, self.mu_vals[i], self.Tmax) for x in x_vals]
		#     rho_data = assemble(interpolate(self.rho[i],P0DG))

		#     plt.figure(figsize=(8, 5))
		#     plt.plot(x_vals, rho_data.dat.data_ro, label=f"DG (μ = {self.mu_vals[i]:.3f})", linewidth=2)
		#     plt.plot(x_vals, exact_vals, label="Exact", linestyle='--', linewidth=2)
		#     plt.xlabel("x") 
		#     plt.ylabel(r"$\rho(x, \mu)$")
		#     plt.title(rf"$\mu = {self.mu_vals[i]:.3f}$, t = {self.Tmax:.4f}")
		#     plt.legend()
		#     plt.grid(True)
		#     plt.tight_layout()
		#     plt.savefig(os.path.join(plot_dir, f"rho_vs_exact_mu_{i}_t_{self.Tmax:.4f}.png"))
		#     plt.close()

		#Plot Er(x)
		# #exact_Er_vals =[self.exact_Er(x, self.Tmax) for x in x_vals]
		Er_data = assemble(interpolate(self.Er,P0DG))
		#exact_Er = Function(self.V).project(self.exact_Er(self.x[0], self.Tmax))
		# #Er_data = assemble(interpolate((exact_Er-self.Er),P0DG))
		
		plt.figure(figsize=(8, 5))
		plt.plot(x_vals, Er_data.dat.data_ro, label="DG $E_r$", linewidth=2)
		# #plt.plot(x_vals, exact_Er_vals, label="Exact $E_r$", linestyle='--', linewidth=2)
		plt.xlabel("x")
		plt.ylabel(r"$E_r(x)$")
		plt.title(f"$E_r$ at t = {self.Tmax:.4f}")
		plt.legend()
		plt.grid(True)
		plt.tight_layout()
		plt.savefig(os.path.join(plot_dir, f"Er_vs_exact_t_{self.Tmax:.4f}.png"))
		plt.close()

		# # Plot F(x)
		# #exact_F_vals =[self.exact_F(x, self.Tmax) for x in x_vals]
		# F_data = assemble(interpolate(self.F,P0DG))
		# #exact_F = Function(self.V).project(self.exact_F(self.x[0], self.Tmax))
		# #F_data = assemble(interpolate((exact_F - self.F),P0DG))
		# plt.figure(figsize=(8, 5))
		# plt.plot(x_vals, F_data.dat.data_ro, label="DG $F$", linewidth=2)
		# #plt.plot(x_vals, exact_F_vals, label="Exact $F", linestyle='--', linewidth=2)
		# plt.xlabel("x")
		# plt.ylabel(r"$F(x)$")
		# plt.title(f"$F$ at t = {self.Tmax:.4f}")
		# plt.legend()
		# plt.grid(True)
		# plt.tight_layout()
		# plt.savefig(os.path.join(plot_dir, f"F_vs_exact_t_{self.Tmax:.4f}.png"))
		# plt.close()

		# # Plot rho moments
		# zero_moment_data = assemble(interpolate(self.zero_moment_rho,P0DG))
		# plt.figure(figsize=(8, 5))
		# plt.plot(x_vals, zero_moment_data.dat.data_ro, linewidth=2)
		# plt.xlabel("x")
		# plt.title(f"zero moment at t = {self.Tmax:.4f}")
		# plt.legend()
		# plt.grid(True)
		# plt.tight_layout()
		# plt.savefig(os.path.join(plot_dir, f"Zero_moment_{self.Tmax:.4f}.png"))
		# plt.close()

		# # Plot invariants 
		# first_moment_vals = assemble(interpolate(self.first_moment_rho,P0DG))
		# plt.figure(figsize=(8, 5))
		# plt.plot(x_vals, first_moment_vals.dat.data_ro, linewidth=2)
		# plt.xlabel("x")
		# plt.title(f"first moment at t = {self.Tmax:.4f}")
		# plt.legend()
		# plt.grid(True)
		# plt.tight_layout()
		# plt.savefig(os.path.join(plot_dir, f"First_moment_{self.Tmax:.4f}.png"))
		# plt.close()


		# # Plotting test for the Thermal variable T
		# Er_data = assemble(interpolate(self.Er,P0DG))
		# T_data  = assemble(interpolate(self.T,P0DG))
		
		# plt.figure(figsize=(8, 5))
		# plt.plot(x_vals, (Er_data.dat.data_ro)**0.25, label="$E_r^(1/4)$", linewidth=2)
		# plt.plot(x_vals, T_data.dat.data_ro, label="$T$", linestyle='--', linewidth=2)
		# plt.xlabel("x")
		# plt.ylabel("Test")
		# plt.title(f"Test at t = {self.Tmax:.4f}")
		# plt.legend()
		# plt.grid(True)
		# plt.tight_layout()
		# plt.savefig(os.path.join(plot_dir, f"Test_at_t_{self.Tmax:.4f}.png"))
		# plt.close()

#         plot_dir = "OtherPlots"
#         os.makedirs(plot_dir, exist_ok=True)
		
#         # Exact solutions for comparison
#         Er_exact = Function(self.V)
#         Er_exact.interpolate(self.exact_Er(self.x[0], self.Tmax))
#         F_exact = Function(self.V)
#         F_exact.interpolate(self.exact_F(self.x[0], self.Tmax))
		
#         # Plot approximated Er(x)
#         plt.figure(figsize=(8, 5))
#         fplt.plot(self.Er, label="DG $E_r$", linewidth=2, color='blue')
#         plt.xlabel("x")
#         plt.ylabel(r"$E_r(x)$")
#         plt.title(f"$E_r$ at t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"Er_t_{self.Tmax:.4f}.png"))
#         plt.close()

#         # Plot exact Er(x)
#         plt.figure(figsize=(8, 5))
#         fplt.plot(Er_exact, label="Exact $E_r$", linewidth=2, color='red')
#         plt.xlabel("x")
#         plt.ylabel(r"$E_r(x)$")
#         plt.title(f"$E_r$ at t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"Exact_Er_t_{self.Tmax:.4f}.png"))
#         plt.close()

#         # Plot F(x)
#         plt.figure(figsize=(8, 5))
#         fplt.plot(self.F, label="DG $F$", linewidth=2, color='blue')
#         plt.xlabel("x")
#         plt.ylabel(r"$F(x)$")
#         plt.title(f"$F$ at t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"F_t_{self.Tmax:.4f}.png"))
#         plt.close()

#         # Plot exact_F(x)
#         plt.figure(figsize=(8, 5))
#         fplt.plot(F_exact, label="Exact $F$", linewidth=2, color='red')
#         plt.xlabel("x")
#         plt.ylabel(r"$F(x)$")
#         plt.title(f"$F$ at t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"Exact_F_t_{self.Tmax:.4f}.png"))
#         plt.close()
		
#         # Plot Eddington(x)
#         plt.figure(figsize=(8, 5))
#         fplt.plot(self.Edd, label="DG $Edd$", linewidth=2, color='blue')
#         plt.xlabel("x")
#         plt.ylabel(r"$F(x)$")
#         plt.title(f"$Edd$ at t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"Eddington_t_{self.Tmax:.4f}.png"))
#         plt.close()
#         #Plot Eddington(x)
#         plt.figure(figsize=(8, 5))
#         fplt.plot(self.Edd, label="DG $Edd$", linewidth=2, color='blue')
#         plt.xlabel("x")
#         plt.ylabel(r"$Edd(x)$")
#         plt.title(f"$Edd$ at t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"Eddington_t_{self.Tmax:.4f}.png"))
#         plt.close()
#         #Plot source1(x, mu) for each mu value
#         # i in range(self.N):
#         source_1 = Function(self.V).interpolate(self.grad_Edd)
#         plt.figure(figsize=(8, 5))
#         fplt.plot(source_1, label=f"DG (μ = {self.mu_vals[i]:.3f})", linewidth=2)
#         plt.xlabel("x") 
#         plt.ylabel(r"$s_1$")
#         plt.title(rf"$\mu = {self.mu_vals[i]:.3f}$, t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"source_1_t_{self.Tmax:.4f}.png"))
#         plt.close()

#                 #Plot source2(x, mu) for each mu value
#         source_2 = Function(self.V).interpolate(self.grad_Er)
# #        source_2 = Function(self.V).interpolate(self.mu[self.N-1]*(1.5*self.Edd-self.rho[self.N-1])*self.grad_Er/self.Er)
#         fplt.plot(source_2, label=f"DG (μ = {self.mu_vals[i]:.3f})", linewidth=2)
#         plt.xlabel("x") 
#         plt.ylabel(r"$s_2$")
#         plt.title(rf"$\mu = {self.mu_vals[i]:.3f}$, t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"source_2_t_{self.Tmax:.4f}.png"))
#         plt.close()
#                 #Plot source3(x, mu) for each mu value
#         #source_3 = Function(self.V).interpolate((self.rho[self.N-1]-1.5*self.mu[self.N-1]**2)*self.grad_F/self.Er)            
#         fplt.plot(self.grad_F, label=f"DG (μ = {self.mu_vals[i]:.3f})", linewidth=2)
#         plt.xlabel("x") 
#         plt.ylabel(r"$s_3$")
#         plt.title(rf"$\mu = {self.mu_vals[self.N-1]:.3f}$, t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"source_3_t_{self.Tmax:.4f}.png"))
#         plt.close()

#         # Pollo term
#         #pollo=Function(self.V).interpolate((self.rho[self.N-1]-1.5*self.mu[self.N-1]**2))
#         pollo=Function(self.V).interpolate(self.rho[self.N-1])
#         fplt.plot(pollo, label=f"DG (μ = {self.mu_vals[i]:.3f})", linewidth=2)
#         plt.xlabel("x") 
#         plt.ylabel(r"$s_3$")
#         plt.title(rf"$\mu = {self.mu_vals[self.N-1]:.3f}$, t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"rho_at_t_{self.Tmax:.4f}.png"))
#         plt.close()
#         #total source
#         source_1 = Function(self.V).interpolate(1.5*self.mu[self.N-1]*self.grad_Edd)
#         source_2 = Function(self.V).interpolate(self.mu[self.N-1]*(1.5*self.Edd-self.rho[self.N-1])*self.grad_Er/self.Er)
#         source_3 = Function(self.V).interpolate((self.rho[self.N-1]-1.5*self.mu[self.N-1]**2)*self.grad_F/self.Er)
															
#         total_source = Function(self.V).interpolate(source_1 + source_2+source_3)  
#         plt.figure(figsize=(8, 5))
#         fplt.plot(total_source, label=f"DG (μ = {self.mu_vals[self.N-1]:.3f})", linewidth=2)
#         plt.xlabel("x") 
#         plt.ylabel(r"$total_source$")
#         plt.title(rf"$\mu = {self.mu_vals[self.N-1]:.3f}$, t = {self.Tmax:.4f}")
#         plt.legend()
#         plt.grid(True)
#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_dir, f"total_source_t_{self.Tmax:.4f}.png"))
#         plt.close()
#         print(f"Plots saved to {plot_dir}/")

# Add these methods to your MomentSolver class:
	def save_data(self, function, name,t):
		directory_name = 'DataSolutions'
		os.makedirs(directory_name, exist_ok=True)

		filename = os.path.join(directory_name, f"{name}_at_t_{t:.4f}.txt")

		coords_func = Function(self.V)
		coords_func.interpolate(self.x[0])
		x_coords = coords_func.dat.data_ro

		data_array = np.column_stack((x_coords, function.dat.data_ro))

		np.savetxt(filename, data_array,fmt='%.16e',delimiter='\t')

		print(f"Data saved to {filename}")

	def save_reference_solution(self, filename="reference_solution.txt"):
		"""
		Save rho solutions to a text file for later use as reference.

		Parameters:
		-----------
		filename : str
			Output filename (should end in .txt)
		"""
		# Create directory if needed
		directory = os.path.dirname(filename)
		if directory and not os.path.exists(directory):
			os.makedirs(directory, exist_ok=True)

		# For DG spaces, we need to get coordinates at the DOF locations
		# Create a coordinate function in the same space
		coords_func = Function(self.V)
		coords_func.interpolate(self.x[0])
		x_coords = coords_func.dat.data_ro


		# Combine into array: [x, rho_1, rho_2, ..., rho_N]]
		data_array = np.column_stack((x_coords, *[self.rho[i].dat.data_ro for i in range(self.N)]))

		# Create header with metadata
		header = f"""Reference Solution
		Time: {self.Tmax}
		Nx: {self.Nx}
		Degree: {self.degree}
		Epsilon: {self.epsilon}
		Left: {self.left}
		Right: {self.right}
		Columns: x  rho_0 ... rho_{self.N-1}"""

		# Save to text file
		np.savetxt(filename, data_array, 
					header=header,
					fmt='%.16e',  # High precision
					delimiter='\t')

		print(f"Reference solution saved to {filename}")
		print(f"  {len(self.rho[0].dat.data_ro)} data points")

	def load_reference_solution(self, filename="reference_solution.txt"):
		"""
		Load rho_0 ... rho_{N-1} reference solutions from text file.

		Parameters:
		-----------
		filename : str
			Input filename (should end in .txt)
		
		Returns:
		--------
		(N+1)-tuple : (x_ref, rho_0_ref, ..., rho_{N-1}_ref)
			Arrays containing x coordinates and reference solutions
		"""
		# Load the data
		data = np.loadtxt(filename)
	
		x_ref = data[:, 0]              
		rho_ref = [ data[:, i+1] for i in range(self.N)] #Data arrange for rho_0, rho_1, ..., rho_{N-1}    
		print(f"Reference solution loaded from {filename}")
		print(f"  {len(x_ref)} data points")
	
		return x_ref, rho_ref



	def compute_error_vs_reference_space(self, filename="reference_solution.txt"):
		"""
		Compute L2 error between current solution and reference solution from file.
	
		Parameters:
		-----------
		filename : str
			Reference solution filename
		
		Returns:
		--------
		N-tuple : (L2_error_rho_0, L2_error_rho_1, ..., L2_error_rho_{N-1})
		 """
	
		# Load reference data
		x_ref, rho_ref_data= self.load_reference_solution(filename)
	
		mesh_ref = PeriodicIntervalMesh(160, self.Lx)
		V_ref = FunctionSpace(mesh_ref, "DG", self.degree)
		# Create Functions to hold the reference solution
		rho_ref = [Function(V_ref) for _ in range(self.N)]
	
		# Interpolate reference data onto current mesh
		# This assumes the reference was computed on the same mesh
		for i in range(self.N):
			rho_ref[i].dat.data[:] = rho_ref_data[i]
		# Interpolate solution to reference solution mesh
		rho_proj = [interpolate(self.rho[i], V_ref) for i in range(self.N)] 
		# Compute L2 errors
		L2_error_rho = [sqrt(assemble((rho_proj[i] - rho_ref[i]) * (rho_proj[i] - rho_ref[i]) * dx(domain=mesh_ref))) for i in range(self.N)]


		return L2_error_rho

