#import libs
import numpy as np

#Contains methods for the basis
#This will hold the int, right, and left bases. The parameter of this basis is the degree of the polynomial.
#Normalized Legendre polynomials shifted at the center point of the interval.
class Basis:
    def __init__(self, quadrature):
        self.N_quad = quadrature.N_quad
        self.right_basis = np.zeros((self.N_quad)) #Basis evaluated on the right.
        self.left_basis = np.zeros((self.N_quad))  #Basis evaluated on the left.
        self.sm= np.zeros((self.N_quad,self.N_quad)) #Stiffness matrix
        self.g, self.w=quadrature.return_quadrature()
        self.initialize_data()
    #-------------------------------------------------------------------------------    
    #Evaluate basis element at a point x
    #-------------------------------------------------------------------------------
    def basis_at(self,p,xx):
        value=1.0
        for s in range(self.N_quad):
            if s != p:
                partial_value = (xx - self.g[s]) / (self.g[p] - self.g[s])
                value *= partial_value
        return value
    # Given coefficients arr, evalutes the polynomial at the point xx.
    def evaluate(self, arr, xx): # this will calculate the summation of the basis_at(p,xx)*arr[p] where degree p
        basis_values = np.array([self.basis_at(p,xx) for p in range(self.N_quad)])
        return np.dot(arr, basis_values)
    #-------------------------------------------------------------------------------
    # Initialize the basis lists and matrices.
    def initialize_data(self):
        # Compute the stiffness matrix
        for p in range(self.N_quad):
            for q in range(self.N_quad):
                if p == q:  # Diagonal entries
                    factor = 0.0
                    for s in range(self.N_quad):
                        if p != s:
                            factor += 1.0 / (self.g[p] - self.g[s])
                    self.sm[p, q] = factor
                else:  # Off-diagonal entries
                    factor = 1.0 / (self.g[p] - self.g[q])
                    for s in range(self.N_quad):
                        if p != s and q != s:
                            factor *= (self.g[q] - self.g[s]) / (self.g[p] - self.g[s])
                    self.sm[p, q] = factor