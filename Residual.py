# Import necessary packages and classes
#import libs
import os
import math
import numpy as np
from scipy.sparse import coo_matrix
from Basis import Basis
from Mesh import Mesh
from Quadrature import Quadrature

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
        self.EvolE_F_sparse_matrix=None
        self.EvolE_E_sparse_matrix=None
        self.Evol_sparse_matrix_F=None
        self.Compute_Evol_sparse_matrix()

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
    
    #Construct evolution matrix for E and F (For now this is just for the test case)
    def Compute_Evol_sparse_matrix(self):
        ###################################
        #This matrices are to used to evolve E 
        C      = self.basis.C
        D      = self.basis.D

        C_min  = self.basis.C_min
        C_plus = self.basis.C_plus
        
        D_min  = self.basis.D_min
        D_plus = self.basis.D_plus
        ###################################
        #This matrices are to used to evolve F
        G      = self.basis.G
        H      =self.basis.H

        G_min  = self.basis.G_min
        G_plus = self.basis.G_plus

        H_min = self.basis.H_min
        H_plus = self.basis.H_plus

        ###################################
        rows, cols, evolE_F, evolE_E, evolF_E, evolF_F = [], [], [], [], [], []

        #First fill out the diagonals. 
        for l in range(self.N_elements):
            for p in range(self.k+1):
                for q in range(self.k+1):
                    index_p=l*(self.k+1)+p
                    index_q=l*(self.k+1)+q
                    rows.append(index_p)
                    cols.append(index_q)
                    evolE_F.append(C[p][q])
                    evolE_E.append(D[p][q])
                    evolF_E.append(G[p][q])
                    evolF_F.append(H[p][q])
        #Fill out the stiffness lower diagonal matrix
        for l in range(self.N_elements):
            if l==0:
                for p in range(self.k+1):
                    for q in range(self.k+1):
                        index_p=p
                        index_q=(self.N_elements-1)*(self.k+1)+q
                        rows.append(index_p)
                        cols.append(index_q)
                        evolE_F.append(C_min[p][q])
                        evolE_E.append(D_min[p][q])
                        evolF_E.append(G_min[p][q])
                        evolF_F.append(H_min[p][q])       
            else: 
                for p in range(self.k+1):
                    for q in range(self.k+1):
                        index_p=l*(self.k+1)+p
                        index_q=(l-1)*(self.k+1)+q
                        rows.append(index_p)
                        cols.append(index_q)
                        evolE_F.append(C_min[p][q])
                        evolE_E.append(D_min[p][q])
                        evolF_E.append(G_min[p][q])
                        evolF_F.append(H_min[p][q]) 
        #Fill out the stiffness upper diagonal matrix
        for l in range(self.N_elements):
            if l==self.N_elements-1:
                for p in range(self.k+1):
                    for q in range(self.k+1):
                        index_p=(self.N_elements-1)*(self.k+1)+p
                        index_q=q
                        rows.append(index_p)
                        cols.append(index_q)
                        evolE_F.append(C_plus[p][q])
                        evolE_E.append(D_plus[p][q])
                        evolF_E.append(G_plus[p][q])
                        evolF_F.append(H_plus[p][q])       
            else: 
                for p in range(self.k+1):
                    for q in range(self.k+1):
                        index_p=l*(self.k+1)+p
                        index_q=(l+1)*(self.k+1)+q
                        rows.append(index_p)
                        cols.append(index_q)
                        evolE_F.append(C_plus[p][q])
                        evolE_E.append(D_plus[p][q])
                        evolF_E.append(G_plus[p][q])
                        evolF_F.append(H_plus[p][q])
        #Create the COO matrix 
        self.EvolE_F_sparse_matrix=coo_matrix((evolE_F, (rows, cols)), shape=(self.N_elements*(self.k + 1), self.N_elements*(self.k + 1)))
        self.EvolE_E_sparse_matrix=coo_matrix((evolE_E, (rows, cols)), shape=(self.N_elements*(self.k + 1), self.N_elements*(self.k + 1)))
        ###################################
        self.EvolF_E_sparse_matrix=coo_matrix((evolF_E, (rows, cols)), shape=(self.N_elements*(self.k + 1), self.N_elements*(self.k + 1)))
        self.EvolF_F_sparse_matrix=coo_matrix((evolF_F, (rows, cols)), shape=(self.N_elements*(self.k + 1), self.N_elements*(self.k + 1)))
        ##################################
        self.EvolE_F_sparse_matrix.data*=2.0/self.dx/self.eps
        self.EvolE_E_sparse_matrix.data*=2.0/self.dx/self.eps
        self.EvolF_E_sparse_matrix.data*=2.0/self.dx/self.eps
        self.EvolF_F_sparse_matrix.data*=2.0/self.dx/self.eps
        ##################################
    #    #Given rho it computes the discretized Eddington factor.
    def Compute_Eddington_factor(self,rho):

        eddington=np.zeros(self.N_elements*(self.k + 1))
        for i in range(self.N_elements):
            for l in range(self.k+1):
                index=i*(self.k+1)+l
                eddington[index] = np.dot(self.wp, rho[:, index])
        
        return eddington 
    #Computes residual for the energy.
    def Compute_Residual_Er(self,Er,F):
        dLEr=np.zeros(self.N_elements*(self.k + 1))      
        dLEr_1=self.EvolE_F_sparse_matrix.dot(F)   
        dLEr_2=self.EvolE_E_sparse_matrix.dot(Er)   
        dLEr = dLEr_1+dLEr_2                                          
        return dLEr
    #----------------------------------------------
    #Computes residual for the energy.
    def Compute_Residual_F(self,Er,F):
        dLF=np.zeros(self.N_elements*(self.k + 1))      
        dLF_1=self.EvolF_E_sparse_matrix.dot(Er)   
        dLF_2=self.EvolF_F_sparse_matrix.dot(F)   
        dLF = dLF_1+dLF_2                                          
        return dLF