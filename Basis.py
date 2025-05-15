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

        # # Compute the left and right face evaluation of the Lagrange polynomial
        # self.right_basis[:] = 1.0
        # self.left_basis[:] = 1.0
        # for p in range(self.N_quad):
        #     for s in range(self.N_quad):
        #         if p == s:
        #             mf_ph = 1.0
        #             mf_mh = 1.0
        #         else:
        #             mf_ph = (0.5 - self.g[s]) / (self.g[p] - self.g[s])
        #             mf_mh = (-0.5 - self.g[s]) / (self.g[p] - self.g[s])
        #         self.right_basis[p] *= mf_ph
        #         self.left_basis[p] *= mf_mh
        

#-------------------------------------------------------------------------------
# This the old class when using the Legendre polynomials.
#--------------------------------------------------------------------------------

# #import libs
# import numpy as np
# from scipy.sparse import coo_matrix
# import math

# #Contains methods for the basis
# #This will hold the int, right, and left bases. The parameter of this basis is the degree of the polynomial.
# #Normalized Legendre polynomials shifted at the center point of the interval.
# class Basis:
#     def __init__(self, degree, Number_of_quadrauture_points_x):
#         self.degree = degree
#         self.right_basis = np.zeros((self.degree+1))#np.zeros((3*self.degree+1))
#         self.left_basis  = np.zeros((self.degree+1))
#         self.g, self.w   =  np.polynomial.legendre.leggauss(Number_of_quadrauture_points_x) #Gauss points and weights in physical space x
#         self.Vol           = np.zeros((self.degree+1,self.degree+1)) #This is S in my notes. Volume matrix
#         self.C           =np.zeros((self.degree+1,self.degree+1)) #This is S+0.5*C in my notes
#         self.C_min       = np.zeros((self.degree+1,self.degree+1)) #This is 0.5*C_min in my notes
#         self.C_plus      = np.zeros((self.degree+1,self.degree+1)) #This is -0.5*C_plus in my notes
#         self.precomputed_weights = np.zeros((self.degree + 1, self.degree + 1, len(self.g))) 
#         self.left_left_outer = np.zeros((self.degree+1,self.degree+1))
#         self.right_right_outer = np.zeros((self.degree+1,self.degree+1))    
#         self.left_right_outer = np.zeros((self.degree+1,self.degree+1))
#         self.right_left_outer = np.zeros((self.degree+1,self.degree+1))
#         self.basis_at_gauss   = np.zeros((self.degree+1,len(self.g))) #This is the basis at the gauss points
#         self.initialize_data()

# #Computes the basis function i at the point x, in this case, normalized Legendre polynomials.
#     def basis_at(self,i,xx):
#         lagrange_val = 0.0
#         if self.degree==0:
#             if i==0:
#                 lagrange_val = math.sqrt(2.0) / 2.0
#             # else:
#             #     print("error in basis lagrangetion") 
#         elif self.degree == 1:
#             if i == 0:
#                 lagrange_val = math.sqrt(2.0) / 2.0
#             elif i == 1:
#                 lagrange_val = xx * math.sqrt(6.0) / 2.0
#             # else:
#             #     print("error in basis lagrangetion")
        
#         elif self.degree == 2:
#             if i == 0:
#                 lagrange_val = math.sqrt(2.0) / 2.0
#             elif i == 1:
#                 lagrange_val = xx * math.sqrt(6.0) / 2.0
#             elif i == 2:
#                 lagrange_val = (3.0 * xx ** 2 - 1.0) * math.sqrt(10.0) / 4.0
#             # else:
#             #     print("error in basis lagrangetion")
    
#         elif self.degree == 3:
#             if i == 0:
#                 lagrange_val = math.sqrt(2.0) / 2.0
#             elif i == 1:
#                 lagrange_val = xx* math.sqrt(6.0) / 2.0
#             elif i == 2:
#                 lagrange_val = (3.0 * xx ** 2 - 1.0) * math.sqrt(10.0) / 4.0
#             elif i == 3:
#                 lagrange_val = (5.0 * xx ** 3 - 3.0 * xx) * math.sqrt(14.0) / 4.0
#             # else:
#             #     print("error in basis lagrangetion")
    
#         return lagrange_val 

# #Computes the derivative of the basis function i at the point xx, in this case, normalized Legendre polynomials.
#     def dx_basis_at(self,i,xx):
#         dx_lagran_val = 0.0 
#         if self.degree==0:
#             if i==0:
#                 dx_lagran_val = 0.0
#             # else:
#             #     print("error in basis lagrangetion") 
#         elif self.degree == 1:
#             if i == 0:
#                 dx_lagran_val = 0.0
#             elif i == 1:
#                 dx_lagran_val = math.sqrt(6.0) / 2.0       
#             # else:
#             #     print("error in basis lagrangetion")

#         elif self.degree == 2:
#             if i == 0:
#                 dx_lagran_val = 0.0
#             elif i == 1:
#                 dx_lagran_val = math.sqrt(6.0) / 2.0
#             elif i == 2:
#                 dx_lagran_val = (3.0 * math.sqrt(10.0) / 2.0) * xx
#             # else:
#             #     print("error in basis lagrangetion")
#         elif self.degree == 3:
#             if i == 0:
#                 dx_lagran_val = 0.0
#             elif i == 1:
#                 dx_lagran_val = math.sqrt(6.0) / 2.0
#             elif i == 2:
#                 dx_lagran_val = (3.0 * math.sqrt(10.0) / 2.0) * xx
#             elif i == 3:
#                 dx_lagran_val = (15.0 * xx ** 2 - 3.0) * math.sqrt(14.0) / 4.0
#             # else:
#             #     print("error in basis lagrangetion")
#         # else:
#         #     print("error in basis lagrangetion")

#         return dx_lagran_val


#     # Initialize the basis lists and matrices.
#     def initialize_data(self):
        
#         # Precompute the basis values at the Gauss points
#         for l in range(self.degree+1):        
#             self.basis_at_gauss[l]=self.basis_at(l, self.g) 
#         # Precompute basis values at -1 and 1 for left and right boundaries
#         self.left_basis = [self.basis_at(l, -1.0) for l in range(self.degree + 1)]
#         self.right_basis = [self.basis_at(l, 1.0) for l in range(self.degree + 1)]
        
#         #Precompute the outer products of basis functions.
#         self.left_left_outer = np.outer(self.left_basis, self.left_basis)
#         self.right_right_outer = np.outer(self.right_basis, self.right_basis)
#         self.left_right_outer = np.outer(self.left_basis, self.right_basis)
#         self.right_left_outer = self.left_right_outer.T
    
#         # Precompute the product of weights and basis functions for efficiency
#         for point in range(len(self.g)):
#             for m in range(self.degree + 1):
#                 for n in range(self.degree + 1):
#                     self.precomputed_weights[m, n, point] = (
#                             self.dx_basis_at(m, self.g[point]) *
#                             self.basis_at(n, self.g[point]) *
#                             self.w[point]
#                         )
#         # Compute diagonal matrix for evolution matrix
#         for m in range(self.degree + 1):
#             for n in range(self.degree + 1):
#                 self.Vol[m,n] = np.sum([self.precomputed_weights[m, n, point]
#                                  for point in range(len(self.g))])
#                 self.C[m, n] = 0.5 * (self.left_basis[m] * self.left_basis[n] - 
#                                       self.right_basis[m] * self.right_basis[n]) + self.Vol[m, n]
                    
#         # Compute C_min matrix and C_plus matrix
#         self.C_min  = 0.5*self.left_right_outer
#         self.C_plus = -self.C_min.T

