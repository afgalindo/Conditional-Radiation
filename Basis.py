#import libs
import numpy as np
from scipy.sparse import coo_matrix
import math
from Quadrature import Quadrature

#Contains methods for the basis
#This will hold the int, right, and left bases. The parameter of this basis is the degree of the polynomial.
#Normalized Legendre polynomials shifted at the center point of the interval.
class Basis:
    def __init__(self, degree):
        self.degree = degree
        self.right_basis = np.zeros((self.degree+1))#np.zeros((3*self.degree+1))
        self.left_basis  = np.zeros((self.degree+1))
        self.C           =np.zeros((self.degree+1,self.degree+1)) #This is S+0.5*C in my notes
        self.D           = np.zeros((self.degree+1,self.degree+1)) #This is -D in my notes
        self.C_min       = np.zeros((self.degree+1,self.degree+1)) #This is 0.5*C_min in my notes
        self.C_plus      = np.zeros((self.degree+1,self.degree+1)) #This is -0.5*C_plus in my notes
        self.D_min       = np.zeros((self.degree+1,self.degree+1)) #This is 0.5*D_min in my notes
        self.D_plus      = np.zeros((self.degree+1,self.degree+1)) #This is 0.5*D_plus in my notes
        self.G           = np.zeros((self.degree+1,self.degree+1)) #This is S+0.5*C in my notes
        self.H           = np.zeros((self.degree+1,self.degree+1)) #This is -D in my notes
        self.G_min      = np.zeros((self.degree+1,self.degree+1)) #This is 0.5*C_min in my notes
        self.G_plus     = np.zeros((self.degree+1,self.degree+1)) #This is -0.5*C_plus in my notes
        self.H_min      = np.zeros((self.degree+1,self.degree+1)) #This is 0.5*D_min in my notes
        self.H_plus     = np.zeros((self.degree+1,self.degree+1)) #This is 0.5*D_plus in my notes 
        self.initialize_data()

#Computes the basis function i at the point x, in this case, normalized Legendre polynomials.
    def basis_at(self,i,xx):
        lagrange_val = 0.0
        if self.degree==0:
            if i==0:
                lagrange_val = math.sqrt(2.0) / 2.0
            # else:
            #     print("error in basis lagrangetion") 
        elif self.degree == 1:
            if i == 0:
                lagrange_val = math.sqrt(2.0) / 2.0
            elif i == 1:
                lagrange_val = xx * math.sqrt(6.0) / 2.0
            # else:
            #     print("error in basis lagrangetion")
        
        elif self.degree == 2:
            if i == 0:
                lagrange_val = math.sqrt(2.0) / 2.0
            elif i == 1:
                lagrange_val = xx * math.sqrt(6.0) / 2.0
            elif i == 2:
                lagrange_val = (3.0 * xx ** 2 - 1.0) * math.sqrt(10.0) / 4.0
            # else:
            #     print("error in basis lagrangetion")
    
        elif self.degree == 3:
            if i == 0:
                lagrange_val = math.sqrt(2.0) / 2.0
            elif i == 1:
                lagrange_val = xx* math.sqrt(6.0) / 2.0
            elif i == 2:
                lagrange_val = (3.0 * xx ** 2 - 1.0) * math.sqrt(10.0) / 4.0
            elif i == 3:
                lagrange_val = (5.0 * xx ** 3 - 3.0 * xx) * math.sqrt(14.0) / 4.0
            # else:
            #     print("error in basis lagrangetion")
    
        return lagrange_val 

#Computes the derivative of the basis function i at the point xx, in this case, normalized Legendre polynomials.
    def dx_basis_at(self,i,xx):
        dx_lagran_val = 0.0 
        if self.degree==0:
            if i==0:
                dx_lagran_val = 0.0
            # else:
            #     print("error in basis lagrangetion") 
        elif self.degree == 1:
            if i == 0:
                dx_lagran_val = 0.0
            elif i == 1:
                dx_lagran_val = math.sqrt(6.0) / 2.0       
            # else:
            #     print("error in basis lagrangetion")

        elif self.degree == 2:
            if i == 0:
                dx_lagran_val = 0.0
            elif i == 1:
                dx_lagran_val = math.sqrt(6.0) / 2.0
            elif i == 2:
                dx_lagran_val = (3.0 * math.sqrt(10.0) / 2.0) * xx
            # else:
            #     print("error in basis lagrangetion")
        elif self.degree == 3:
            if i == 0:
                dx_lagran_val = 0.0
            elif i == 1:
                dx_lagran_val = math.sqrt(6.0) / 2.0
            elif i == 2:
                dx_lagran_val = (3.0 * math.sqrt(10.0) / 2.0) * xx
            elif i == 3:
                dx_lagran_val = (15.0 * xx ** 2 - 3.0) * math.sqrt(14.0) / 4.0
            # else:
            #     print("error in basis lagrangetion")
        # else:
        #     print("error in basis lagrangetion")

        return dx_lagran_val


    # Initialize the basis lists and matrices.
    def initialize_data(self):
        # Quadrature initialization
        quadrature = Quadrature(3)
        g, w = quadrature.g, quadrature.w  # Nodes and weights for quadrature

        # Precompute basis values at -1 and 1 for left and right boundaries
        self.left_basis = [self.basis_at(l, -1.0) for l in range(self.degree + 1)]
        self.right_basis = [self.basis_at(l, 1.0) for l in range(self.degree + 1)]
        
        # Compute diagonal matrix for evolution matrix
        for m in range(self.degree + 1):
            for n in range(self.degree + 1):
                # Compute volume integral using quadrature
                volume = np.sum(
                    self.dx_basis_at(m, g) * self.basis_at(n, g) * w
                 )
                # Update diagonal matrix
                self.C[m, n] = 0.5*(self.left_basis[m] * self.left_basis[n]-self.right_basis[m] * self.right_basis[n])+volume
                self.G[m, n] = (0.5*(self.left_basis[m] * self.left_basis[n]-self.right_basis[m] * self.right_basis[n])+volume)*(1.0/3.0)
        # Compute C_min matrix and C_plus matrix
        self.C_min  = 0.5*np.outer(self.left_basis, self.right_basis)
        self.C_plus = -self.C_min.T
        # Compute D_min matrix and D_plus matrix
        self.D      = -np.sqrt(1.0/3.0)*(np.outer(self.right_basis, self.right_basis)+np.outer(self.left_basis, self.left_basis))
        self.D_min  = np.sqrt(1.0/3.0)*np.outer(self.left_basis, self.right_basis)
        self.D_plus = self.D_min.T
        # Compute G_min matrix and G_plus matrix
        self.G_min = 0.5*np.outer(self.left_basis, self.right_basis)*(1.0/3.0)
        self.G_plus= -self.G_min.T
        #Compute H_min matrix and H_plus matrix
        self.H     = -np.sqrt(1.0/3.0)*(np.outer(self.right_basis, self.right_basis)+np.outer(self.left_basis, self.left_basis))
        self.H_min = np.outer(self.left_basis, self.right_basis)*np.sqrt(1.0/3.0)
        self.H_plus= self.H_min.T
