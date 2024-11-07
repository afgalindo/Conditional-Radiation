#Here I will solve for the coefficients. using Discontinuois Galerkin method
import numpy as np
import math 
from Mesh import Mesh
from Basis import Basis
from Quadrature import Quadrature


#This will hold the int, right, and left bases. The parameter of this basis is the degree of the polynomial.
#i.e Normalized Legendre Polynomials. 
class Kinetic:
    def __init__(self,quadrature,mesh,basis):
        self.N   =self.quadrature.N_quad  #Gauss-Legendre quadrature
        self.N_x =self.mesh.N_x           #Number of elements in the physical space x.
        self.k   =self.basis.degree       #Polynomial degree basis.
        #-----------
        # Initialize rho as a list of zero arrays
        self.rho =[np.zeros((self.N_x, self.k + 1)) for _ in range(self.N)]   
        self.Er  =np.zeros((self.N_x,self.k+1)) #DG coefficients for the radiation energy Er. 
        self.F   =np.zeros((self.N_x,self.k+1)) #DG coefficients for the radiation flux F.
        self.T   =np.zeros((self.N_x,self.k+1)) #DG coefficients for the Temperature T.



    