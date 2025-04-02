# Import necessary packages and classes
#import libs
import os
import math
import numpy as np
from scipy.sparse import coo_matrix
from Basis import Basis
from Mesh import Mesh
from Quadrature import Quadrature
import pandas as pd

# Create class called Residual. The basis and mesh are parameters for the class. Methods: compute Q, compute coefficients
class Residual:
    def __init__(self,mesh, basis, quadrature,sigma,cv,eps): # Note that N_quad WILL NOT be used
        # Physical parameters
        self.sigma = sigma #Opacity
        self.cv    = cv    #Heat capacity
        self.eps   = eps   #epsilon
        # Instances of the differente classes. 
        self.mesh=mesh
        self.basis=basis
        self.quadrature=quadrature
        self.N_elements=mesh.N_x  #Accesing Number of elements from the mesh instance.
        self.dx=mesh.dx           #Accesing element size
        self.x=mesh.x             #Accesing central nodes of the mesh,
        self.range_x=mesh.range_x #Accesing range of the mesh
        self.range_internal_x=mesh.range_internal_x #Accesing range of the mesh
        self.Ng=mesh.Ng           #Accesing number of ghost cells from the mesh instance.
        self.k=basis.degree       #Accesing polynomial degree of the piecewise basis from the Basis instance
        self.Number_Of_Quad_Points=quadrature.N_quad #Quadrature in phase space (angle)
        self.gp, self.wp=quadrature.return_quadrature()
        self.Number_Of_Quad_Points_x=3   #Number of quadrature in physical space (x)
        self.quadrature_in_x=Quadrature(self.Number_Of_Quad_Points_x) #quadrature for the integration in physical space x.
        self.gpx, self.wpx= self.quadrature_in_x.return_quadrature() #Gaussian quadrature in physical space x , nodes and weights.
        ####################################
        self.EvolE_F_sparse_matrix=None
        self.pre_compute_evol_E_F() #Precompute the evolution matrix for E and F. Constant throughout the simulation.
        self.EvolE_E_sparse_matrix=None
        self.EvolF_E_sparse_matrix=None
        self.EvolF_F_sparse_matrix=None
        self.Evol_sparse_matrix_F=None
        #################################
        # To compute evol. matrices     #
        #################################
        self.left_basis = self.basis.left_basis
        self.right_basis = self.basis.right_basis
        #################################
        self.eddington=np.zeros((self.N_elements+2*self.Ng)*(self.k + 1)) #Eddington factor, moving forward it will be precomputed elsewhere.
        self.Compute_Eddington_factor() #Compute the Eddington factor.
        self.Compute_Evol_sparse_matrix() #Compute the evolution matrix for E and F.

        #Functions below for testing purpouses
    def evaluate(self, arr, xx): # this will calculate the summation of the (array * x^p) where degree p
        pol_sum = 0.0
        for p in range(self.basis.degree+1): # degree k
            pol_sum += arr[p] *self.basis.basis_at(p,xx)
        return pol_sum
    #This function computes the L2 projection of a function in the finite element basis.
    def L2_projection(self, function): 
        Projected_f = np.zeros((self.N_elements+2*self.Ng)*(self.k+1)) #Projected_f contains the coefficients of the projection. 
        
        # Perform integral calculations
        for i in self.range_x: # Loop over the elements
            for l in range(self.k+1):
                index=i*(self.k+1)+l
                coefficient = 0.0 # initialize summation
                for point in range(self.Number_Of_Quad_Points_x): 
                    xx=self.x[i]+self.gpx[point]*self.dx*0.5
                    coefficient +=function(xx)*self.basis.basis_at(l,self.gpx[point])*self.wpx[point] # find summation for each weigh1
                Projected_f[index] = coefficient# add summation to matrix

        return Projected_f # return the solution matrix C
    
    #Enforces boundary conditions. For now periodic BC. 
    # @ Coeff are the DG coefficients of the approximation.
    def Enforce_boundary_conditions(self,Coeff):
        #Enforce periodic BC for Coeff
        for p in range(self.k+1):
            Coeff[self.range_x[0]*(self.k+1)+p] = Coeff[self.range_internal_x[-1]*(self.k + 1)+p]
            Coeff[self.range_x[-1]*(self.k + 1)+p] = Coeff[self.range_internal_x[0]*(self.k + 1)+p]

    #----------------------------------------------
    # Precomputes evol_E_F since it is constant throught the whole simulation.
    def pre_compute_evol_E_F(self):
        ###################################
        #This matrices are to used to evolve E. 
        C      = self.basis.C #Good.
        C_min  = self.basis.C_min #Good.
        C_plus = self.basis.C_plus #Good
        ###################################
        rows, cols, evolE_F = [], [], [] #To fill the coo_matrix. 
        #First fill out the diagonal. 
        for l in self.range_internal_x:
            for p in range(self.k+1):
                for q in range(self.k+1):
                    index_p=l*(self.k+1)+p
                    index_q=l*(self.k+1)+q
                    rows.append(index_p)
                    cols.append(index_q)
                    evolE_F.append(C[p][q])
        #Fill out the stiffness lower diagonal matrix
        for l in self.range_internal_x:
            for p in range(self.k+1):
                for q in range(self.k+1):
                    index_p=l*(self.k+1)+p
                    index_q=(l-1)*(self.k+1)+q
                    rows.append(index_p)
                    cols.append(index_q)
                    evolE_F.append(C_min[p][q])

        #Fill out the stiffness upper diagonal matrix
        for l in self.range_internal_x:
            for p in range(self.k+1):
                for q in range(self.k+1):
                    index_p=l*(self.k+1)+p
                    index_q=(l+1)*(self.k+1)+q
                    rows.append(index_p)
                    cols.append(index_q)
                    evolE_F.append(C_plus[p][q])
        #Create the COO matrix
        self.EvolE_F_sparse_matrix=coo_matrix((evolE_F, (rows, cols)), shape=((self.N_elements+2*self.Ng)*(self.k + 1), (self.N_elements+2*self.Ng)*(self.k + 1)))
        #Multiply by the factor 2.0/dx/eps
        self.EvolE_F_sparse_matrix.data*=2.0/self.dx/self.eps

    #Construct evolution matrix for E and F (For now this is just for the test case)
    # @eddington is the Eddington factor. Will be precomputed elsewhere.
    # Needs to be made a parameter later.
    def Compute_Evol_sparse_matrix(self):
        g, w = self.quadrature.g, self.quadrature.w #Quadrature nodes and weights.

        ###################################
        rows, cols, evolE_E, evolF_E, evolF_F = [], [], [], [], [] #To fill the coo_matrix.

        #First fill out the diagonals. 
        for l in self.range_internal_x:
            # Extract the coefficients for evaluation in the cell l
            #############################################################
            edd_coeff=np.zeros(self.k + 1) #extracts the coefficients for evaluation.
            print("l=",l)
            for dgr in range(self.k+1):
                index=l*(self.k+1)+dgr
                edd_coeff[dgr]=self.eddington[index]
                print(self.eddington[index])
            ############################################################
            edd_right=self.evaluate(edd_coeff,  1.0)
            edd_left =self.evaluate(edd_coeff, -1.0)
            ############################
            #Compute D,H locally:
            D= -(np.sqrt(edd_right)*np.outer(self.right_basis, self.right_basis)+np.sqrt(edd_left)*np.outer(self.left_basis, self.left_basis))
            H= D
            G= np.zeros((self.k+1,self.k+1))
            #Compute G locally:
            for m in range(self.k + 1):
                for n in range(self.k + 1):
                    # Compute volume integral using quadrature
                    volume=0.0
                    for point in range(len(g)):
                        eval_edd=self.evaluate(edd_coeff, g[point])
                        volume += eval_edd*self.basis.dx_basis_at(m, g[point]) * self.basis.basis_at(n, g[point]) * w[point]

                    G[m,n] =volume
            #----------------------------------------------------------------
            G +=0.5*edd_left*np.outer(self.left_basis, self.left_basis) - 0.5*edd_right*np.outer(self.right_basis, self.right_basis)
            ############################
            for p in range(self.k+1):
                for q in range(self.k+1):
                    index_p=l*(self.k+1)+p
                    index_q=l*(self.k+1)+q
                    rows.append(index_p)
                    cols.append(index_q)
                    ############################
                    evolE_E.append(D[p][q])
                    evolF_E.append(G[p][q])
                    evolF_F.append(H[p][q])
        #Fill out the stiffness lower diagonal matrix

        for l in self.range_internal_x:
            # Extract the coefficients for evaluation in the cell l
            #############################################################
            edd_coeff=np.zeros(self.k + 1) #extracts the coefficients for evaluation.
            for dgr in range(self.k+1):
                index=l*(self.k+1)+dgr
                edd_coeff[dgr]=self.eddington[index]
            ############################################################
            edd_left =self.evaluate(edd_coeff, -1.0)
            #Compute D_min, G_min, H_min locally:
            D_min= np.sqrt(edd_left)*np.outer(self.left_basis,self.right_basis)
            G_min= 0.5*edd_left*np.outer(self.left_basis, self.right_basis)
            H_min= D_min
            #############################################  
            for p in range(self.k+1):
                for q in range(self.k+1):
                    index_p=l*(self.k+1)+p
                    index_q=(l-1)*(self.k+1)+q
                    rows.append(index_p)
                    cols.append(index_q)
                    evolE_E.append(D_min[p][q])
                    evolF_E.append(G_min[p][q])
                    evolF_F.append(H_min[p][q]) 


        #Fill out the stiffness upper diagonal matrix
        for l in self.range_internal_x:
            # Extract the coefficients for evaluation in the cell l
            #############################################################
            edd_coeff=np.zeros(self.k + 1) #extracts the coefficients for evaluation.
            for dgr in range(self.k+1):
                index=l*(self.k+1)+dgr
                edd_coeff[dgr]=self.eddington[index]
            ############################################################
            edd_right =self.evaluate(edd_coeff, 1.0)
            #Compute D_plus, G_plus, H_plus locally:
            D_plus= np.sqrt(edd_right)*np.outer(self.right_basis,self.left_basis)
            G_plus= -0.5*edd_right*np.outer(self.right_basis, self.left_basis)
            H_plus= D_plus
            for p in range(self.k+1):
                for q in range(self.k+1):
                    index_p=l*(self.k+1)+p
                    index_q=(l+1)*(self.k+1)+q
                    rows.append(index_p)
                    cols.append(index_q)
                    evolE_E.append(D_plus[p][q])
                    evolF_E.append(G_plus[p][q])
                    evolF_F.append(H_plus[p][q])

        #Create the COO matrix 
        self.EvolE_E_sparse_matrix=coo_matrix((evolE_E, (rows, cols)), shape=((self.N_elements+2*self.Ng)*(self.k + 1), (self.N_elements+2*self.Ng)*(self.k + 1)))
        ###################################
        self.EvolF_E_sparse_matrix=coo_matrix((evolF_E, (rows, cols)), shape=((self.N_elements+2*self.Ng)*(self.k + 1), (self.N_elements+2*self.Ng)*(self.k + 1)))
        self.EvolF_F_sparse_matrix=coo_matrix((evolF_F, (rows, cols)), shape=((self.N_elements+2*self.Ng)*(self.k + 1), (self.N_elements+2*self.Ng)*(self.k + 1)))
        ##################################
        #Multiply by the factor 2.0/dx/eps
        self.EvolE_E_sparse_matrix.data*=2.0/self.dx/self.eps
        self.EvolF_E_sparse_matrix.data*=2.0/self.dx/self.eps
        self.EvolF_F_sparse_matrix.data*=2.0/self.dx/self.eps

        ##################################
    #    #Given rho it computes the discretized Eddington factor.
    #    #When integrating rho in the code, it has to be a parameter of the function.
    def Compute_Eddington_factor(self):

        #eddington=np.zeros((self.N_elements+2*self.Ng)*(self.k + 1))
        # for i in range(self.N_elements):
        #     for l in range(self.k+1):
        #         index=i*(self.k+1)+l
        #         eddington[index] = np.dot(self.wp, rho[:, index])
        for i in self.range_x:
            self.eddington[i*(self.k+1)]=2.0*np.sqrt(2.0)/6.0

        #return eddington 
    #Computes residual for the energy.
    def Compute_Residual_Er(self,Er,F):
        dLEr=np.zeros(self.N_elements*(self.k + 1))      
        dLEr_1=self.EvolE_F_sparse_matrix.dot(F)   
        dLEr_2=self.EvolE_E_sparse_matrix.dot(Er)   
        dLEr = dLEr_1+dLEr_2                                          
        return dLEr
    # Computes residual for the flux.
    def Compute_Residual_F(self,Er,F):
        dLF=np.zeros((self.N_elements+2*self.Ng)*(self.k + 1))      
        dLF_1=self.EvolF_E_sparse_matrix.dot(Er)   
        dLF_2=self.EvolF_F_sparse_matrix.dot(F)   
        dLF = dLF_1+dLF_2                                           
        return dLF
    
    #----------------------------------------------
