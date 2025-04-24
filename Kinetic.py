#Here I will solve for the coefficients. using Discontinuois Galerkin method
import numpy as np
import scipy as sp
import math 
from Mesh import Mesh
from Basis import Basis
from Quadrature import Quadrature
from Residual import Residual
from DGSolver import DGSolver
#This will hold the int, right, and left bases. The parameter of this basis is the degree of the polynomial.
#i.e Normalized Legendre Polynomials. 
class Kinetic:
    def __init__(self,quadrature,mesh,Number_quad_points_in_x,basis,sigma,epsilon,cv,initial_datum,Final_Time):
        #-----Classes--------------------#
        self.residual=Residual(mesh, Number_quad_points_in_x,basis, quadrature,sigma,cv,epsilon)
        self.dg =DGSolver(mesh, Number_quad_points_in_x,basis, quadrature,sigma,cv,epsilon)
        #---------------------------------
        #Initialize physics parameters
        self.eps   =epsilon                #Scale epsilon
        self.sigma =sigma                   #opacity
        self.cv    =cv                      #Heat capacity
        #---------------------------------
        self.Final_Time     =Final_Time              #Tiempo final
        self.current_time=0.0                   #Current time in the simulation.

        #---------------------------------
        #Initialize Numerical parameters
        #---------------------------------
        self.quadrature = quadrature
        self.mesh = mesh
        self.basis = basis
        # Phase space discretization
        self.N                     =self.quadrature.N_quad  #Gauss-Legendre quadrature
        self.mu, self.omega        =self.quadrature.return_quadrature()
        self.omega_times_mu        =self.omega*self.mu #Used to compute the moments of rho.
        # Physical space discretization
        self.N_x                   =self.mesh.N_x           #Number of elements in the physical space x.
        self.Ng                    =self.mesh.Ng             #Number of ghost cells.
        self.k                     =self.basis.degree       #Polynomial degree basis.
        #-----------------------------------
        # Initial datum.
        #-----------------------------------
        self.init_rho=initial_datum[0]
        self.init_Er =initial_datum[1]
        self.init_F  =initial_datum[2]
        #self.init_T  =initial_datum[3]
        #----------------------------------------
        # Initialize rho as a list of zero arrays
        #----------------------------------------
        # Index map (i,p)--> i*(k+1)+p
        self.rho = np.zeros((self.N, (self.N_x + 2 * self.Ng) * (self.k + 1)))  # DG coefficients for the kinetic variable rho.
        self.Er  =np.zeros((self.N_x+2*self.Ng)*(self.k + 1)) #DG coefficients for the radiation energy Er. 
        self.F   =np.zeros((self.N_x+2*self.Ng)*(self.k + 1)) #DG coefficients for the radiation flux F.
        #self.T   =np.zeros(self.N_x*(self.k + 1)) #DG coefficients for the Temperature T. 
        #----------------------------------------
        # Moments of the kinetic rho            
        #----------------------------------------
        self.energy = np.zeros((self.N_x+2*self.Ng)*(self.k + 1)) #Energy of the system.
        self.momentum = np.zeros((self.N_x+2*self.Ng)*(self.k + 1)) #Momentum of the system.
        #----------------------------------------
        # Initialize data via L2-projection     
        #----------------------------------------
        self.Initialize_Data()

    # Initializes the solution structures rho, Er, F and T, 
    # To initialize rho, we evaluate in a Gauss point and then L2-project
    # For Er, F, T we directly apply the L2-projection since they only depend on x.    
    def Initialize_Data(self):
        #Initialize rho        
        for b in range(self.N):
            rho_b = lambda x: self.init_rho(x,self.mu[b])  # Use initial density function `init_rho`
            self.rho[b,:] = self.residual.L2_projection(rho_b)
        #Initialize Er
        self.Er =self.residual.L2_projection(self.init_Er)
        #Initialize F
        self.F  =self.residual.L2_projection(self.init_F)
        #Initialize T
        #elf.T  =self.residual.L2_projection(self.init_T)

 
    def Evolve_Kinetic(self):
        
        while self.current_time <self.Final_Time:
            #square=0.0
            dt = self.dg.compute_dt(self.current_time,self.Final_Time)
            self.rho,self.Er, self.F=self.dg.compute_RK(self.rho,self.Er,self.F,dt)
            self.current_time+=dt
            print(self.current_time)
    
    #This function will compute the invariants of the system.
    def Compute_Moments(self):
        # Compute the energy and momentum
        kp1=self.k+1
        for i in self.mesh.range_internal_x:
            for p in range(kp1):
                index= i*kp1+p 
                self.energy[index]=np.dot(self.rho[:,index],self.omega)
                self.momentum[index]=np.dot(self.rho[:,index],self.omega_times_mu)
    