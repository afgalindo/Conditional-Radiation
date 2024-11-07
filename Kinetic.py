#Here I will solve for the coefficients. using Discontinuois Galerkin method
import numpy as np
import math 
from Mesh import Mesh
from Basis import Basis
from Quadrature import Quadrature
from Residual import Residual

#This will hold the int, right, and left bases. The parameter of this basis is the degree of the polynomial.
#i.e Normalized Legendre Polynomials. 
class Kinetic:
    def __init__(self,quadrature,mesh,basis,sigma,epsilon,cv,initial_datum):
        #-----Classes--------------------#
        self.residual=Residual(mesh, basis,quadrature)
        #---------------------------------
        #Initialize physics parameters
        self.eps   =epsilon                 #Scale epsilon
        self.sigma =sigma                   #opacity
        self.cv    =cv                      #Heat capacity
        #---------------------------------
        #---------------------------------
        #Initialize Numerical parameters
        #---------------------------------
        # Phase space discretization
        self.N         =self.quadrature.N_quad  #Gauss-Legendre quadrature
        self.g, self.w =self.quadrature.return_quadrature()
        # Physical space discretization
        self.N_x       =self.mesh.N_x           #Number of elements in the physical space x.
        self.k         =self.basis.degree       #Polynomial degree basis.
        #-----------------------------------
        # Initial datum.
        #-----------------------------------
        self.init_rho=initial_datum[0]
        self.init_Er =initial_datum[1]
        self.init_F  =initial_datum[2]
        self.init_T  =initial_datum[3]
        #----------------------------------------
        # Initialize rho as a list of zero arrays
        #----------------------------------------
        self.rho =[np.zeros((self.N_x, self.k + 1)) for _ in range(self.N)]   
        self.Er  =np.zeros((self.N_x,self.k+1)) #DG coefficients for the radiation energy Er. 
        self.F   =np.zeros((self.N_x,self.k+1)) #DG coefficients for the radiation flux F.
        self.T   =np.zeros((self.N_x,self.k+1)) #DG coefficients for the Temperature T. 
        #----------------------------------------
        # Initialize data via L2-projection     
        #----------------------------------------
        self.Initialize_Data()

    # Initializes the solution structures rho, Er, F and T, 
    # To initialize rho, we evaluate in a Gauss point and then L2-project
    # For Er, F, T we directly apply the L2-projection since they only depend on x.    
    def Initialize_Data(self):
        #Initiralize rho
        for i in range(self.N):
            rho_i = lambda x: self.rho(x, self.g[i])
            self.rho[i]=self.residual.L2_projection(rho_i)
        #Initialize Er
        self.Er =self.residual.L2_projection(self.init_Er)
        #Initialize F
        self.F  =self.residual.L2_projection(self.init_F)
        #Initialize T
        self.T  =self.residual.L2_projection(self.init_T)