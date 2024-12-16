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
        self.k=basis.degree       #Accesing polynomial degree of the piecewise basis from the Basis instance
        self.Number_Of_Quad_Points=quadrature.N_quad #Quadrature in phase space (angle)
        self.gp, self.wp=quadrature.return_quadrature()
        self.Number_Of_Quad_Points_x=3   #Number of quadrature in physical space (x)
        self.quadrature_in_x=Quadrature(self.Number_Of_Quad_Points_x) #quadrature for the integration in physical space x.
        self.gpx, self.wpx= self.quadrature_in_x.return_quadrature() #Gaussian quadrature in physical space x , nodes and weights.
        self.Evol_sparse_matrix_Er=None
        self.Compute_Evol_sparse_matrix()

    def L2_projection(self, function): 
        Projected_f = np.zeros(self.N_elements*(self.k+1)) #Projected_f contains the coefficients of the projection. 
        
        # Perform integral calculations
        for i in range(self.N_elements): 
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

        Diag  = self.basis.Diag
        Stiff = self.basis.Stiff 

        rows, cols, evol_data = [], [], []

        #First fill out the diagonals. 
        for l in range(self.N_elements):
            for p in range(self.k+1):
                for q in range(self.k+1):
                    index_p=l*(self.k+1)+p
                    index_q=l*(self.k+1)+q
                    rows.append(index_p)
                    cols.append(index_q)
                    evol_data.append(Diag[p][q])
        #Fill out the stiffness matrix
        for l in range(self.N_elements):
            if l==0:
                for p in range(self.k+1):
                    for q in range(self.k+1):
                        index_p=p
                        index_q=(self.N_elements-1)*(self.k+1)+q
                        rows.append(index_p)
                        cols.append(index_q)
                        evol_data.append(Stiff[p][q])
            else: 
                for p in range(self.k+1):
                    for q in range(self.k+1):
                        index_p=l*(self.k+1)+p
                        index_q=(l-1)*(self.k+1)+q
                        rows.append(index_p)
                        cols.append(index_q)
                        evol_data.append(Stiff[p][q])

        #Create the COO matrix 
        self.Evol_sparse_matrix_Er=coo_matrix((evol_data, (rows, cols)), shape=(self.N_elements*(self.k + 1), self.N_elements*(self.k + 1)))
        
        ##################################
        self.Evol_sparse_matrix_Er.data*=2.0/self.dx/self.eps
    #Given rho it computes the discretized Eddington factor.
    def Compute_Eddington_factor(self,rho):

        eddington=np.zeros(self.N_elements*(self.k + 1))
        for i in range(self.N_elements):
            for l in range(self.k+1):
                index=i*(self.k+1)+l
                eddington[index] = np.dot(self.wp, rho[:, index])
        
        return eddington 
    #Computes residual for the energy.
    def Compute_Residual_Er(self,F):
        dLEr=np.zeros(self.N_elements*(self.k + 1))      
        dLEr=self.Evol_sparse_matrix_Er.dot(F)                                             
        return dLEr
    #----------------------------------------------
    #Computes residual for the flux F.
    def Compute_Residual_F(self,Er):
        dLF=np.zeros(self.N_elements*(self.k + 1))
        dLF=self.Evol_sparse_matrix_Er.dot(Er)                                             
        return dLF