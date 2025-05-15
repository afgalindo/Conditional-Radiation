# Import necessary packages and classes
#import libs
import os
import math
import numpy as np
from scipy.sparse import coo_matrix
from Basis import Basis
from Mesh import Mesh
from GLobatto_Quadrature import GLobatto_Quadrature
from GLegendre_Quadrature import GLegendre_Quadrature

# Create class called Residual. The basis and mesh are parameters for the class. Methods: compute Q, compute coefficients
class Residual:
    def __init__(self,mesh,quadrature_in_x,basis, quadrature_in_mu,sigma,cv,eps): # Note that N_quad WILL NOT be used
        # Physical parameters
        self.sigma = sigma #Opacity
        self.cv    = cv    #Heat capacity
        self.eps   = eps   #epsilon
        # Instances of the differente classes. 
        self.mesh=mesh
        self.quadrature_in_x=quadrature_in_x #Quadrature in physical space x.
        self.quadrature=quadrature_in_mu     #Quadrature in phase space (angle)
        self.basis=basis
        # Accesing mesh info.
        self.N_elements=mesh.N_x  #Accesing Number of elements from the mesh instance.
        self.dx=mesh.dx           #Accesing element size
        self.x=mesh.x             #Accesing central nodes of the mesh,
        self.range_x=mesh.range_x #Accesing range of the mesh
        self.range_internal_x=mesh.range_internal_x #Accesing range of the mesh
        self.Ng=mesh.Ng           #Accesing number of ghost cells from the mesh instance.
        # Accesing basis/quadrature in x info
        self.nBas=quadrature_in_x.N_quad #Accesing polynomial degree of the piecewise basis from the Basis instance
        self.gx, self.wx= self.quadrature_in_x.return_quadrature() #Gaussian quadrature in physical space x , nodes and weights.
        #self.mu, self.omega=quadrature_in.return_quadrature()
        #self.weighted_mu_squared   = self.omega*self.mu**2  #Used to compute the eddington factor.
        #self.Number_Of_Quad_Points_x=Number_quad_points_in_x   #Number of quadrature in physical space (x)
        #self.basis_at_gauss=self.basis.basis_at_gauss #This is the basis at the gauss points.
        #################################
        self.Diff_matrix=None #Differentiation sparse matrix to compute the discrete gradient.
        ####################################
        #self.EvolE_F_sparse_matrix=None
        #self.EvolE_E_sparse_matrix=None
        #self.EvolF_E_sparse_matrix=None
        #self.EvolF_F_sparse_matrix=None
        #self.Evol_sparse_matrix_F=None
        ####################################
        #self.Evol_rho_positive_sparse=None
        #self.Evol_rho_negative_sparse=None
        ####################################
        self.pre_compute_sparse_matrices() #Precompute the evolution matrix for E and F. And the Discrete Gradient matrix. Constant throughout the simulation.
        #self.eddington=np.zeros((self.N_elements+2*self.Ng)*(self.k + 1)) #Eddington factor, moving forward it will be precomputed elsewhere.
        #self.Compute_Eddington_factor() #Compute the Eddington factor.
        #self.Compute_Evol_sparse_matrix() #Compute the evolution matrix for E and F.

    # # Sources for test purposes.
    # def source_Er(self,z,t):
    #     return np.cos(z+t)-np.sin(z+t)
    # def source_F(self,z,t):
    #     return 2.0*np.cos(z+t)-z*np.sin(z+t)
    #This function computes the L2 projection of a function in the finite element basis.

    def L2_projection(self, function):
        """Computes the L2 projection of a function onto the nodal DG basis using quadrature"""
        Projected_f = np.zeros((self.N_elements + 2 * self.Ng) * self.nBas)
        for i in self.range_x:  # Loop over elements
            xx = self.x[i] + self.gx * self.dx  # Quadrature / nodal points
            Projected_f[i * self.nBas:(i + 1) * self.nBas] = function(xx)
        return Projected_f

    
    #Enforces boundary conditions. For now periodic BC. 
    # @ Coeff are the DG coefficients of the approximation.
    def enforce_periodic_BC(self,Coeff):
        '''Enforces periodic boundary conditions in x for the coefficients of the Nodal DG approximation'''
        Coeff[self.range_x[0]*self.nBas:(self.range_x[0]+1)*self.nBas] = Coeff[self.range_internal_x[-1]*self.nBas:(self.range_x[-1]+1)*self.nBas]
        Coeff[self.range_x[-1]*self.nBas:(self.range_x[-1]+1)*self.nBas] = Coeff[self.range_internal_x[0]*self.nBas:(self.range_x[0]+1)*self.nBas]

    # ##############################################################################
    # # Given rho, it computes the discretized Eddington factor.                   #
    # # When integrating rho in the code, it has to be a parameter of the function.#
    # ##############################################################################
    # def Compute_Eddington_factor(self,rho):
    #     eddington = np.zeros((self.N_elements + 2 * self.Ng) * (self.k + 1))
    #     for i in self.range_internal_x:
    #         for p in range(self.k + 1):
    #             index = i * (self.k + 1) + p
    #             if(p==0):
    #                 eddington[index] = 2.0/np.sqrt(2.0)
    #     # for i in self.range_internal_x:
    #     #     for p in range(self.k + 1):
    #     #         index = i * (self.k + 1) + p
    #     #         eddington[index] = np.dot(self.weighted_mu_squared,rho[:, index])
    #     return eddington

    # #----------------------------------------------
    # # Precomputes evol_E_F since it is constant throught the whole simulation.
    # # Precomputes the sparse matrix from the discrete gradient calculation.
    def pre_compute_sparse_matrices(self):
        """Computes the sparse matrix for evolving E and F using the COO format this one is kept constant throught the simulation"""

        # Invoke pre-computed matrices
        sm = self.basis.sm
        nBas = self.nBas
        #-----------------------------------------------------------------------------
        dx_inv = 1.0 / self.dx  # Inverse of dx
        w_inv = 1.0/ self.wx #Inverse of Gauss weights.
        ###############################################################################
        """Computes the sparse matrix for the discrete gradient using the COO format"""
        ###############################################################################
        rows, cols = [], []  # COO matrix indices
        Diff_values = []  # Values for the COO matrix

        for i in self.range_internal_x:
            for p in range(nBas):
                index_p = i * nBas + p
                for q in range(nBas):
                    # Diagonal
                    rows.append(index_p)
                    cols.append(i * nBas + q)
                    value = -self.wx[q] * sm[p][q] * w_inv[p]
                    
                    if p == nBas - 1 and q == nBas - 1:
                        value += w_inv[p]
                    
                    Diff_values.append(value)
                    # Lower
                    if p == 0 and q == nBas - 1:
                        rows.append(index_p)
                        cols.append((i - 1) * nBas + q)
                        Diff_values.append(-w_inv[p])

        size = (self.N_elements + 2 * self.Ng) * nBas
        self.Diff_matrix = coo_matrix((np.array(Diff_values) * dx_inv, (rows, cols)), shape=(size, size))
    #     ###################################
    #     rows, cols = [], [] #coo_matrices indexes
    #     evolE_F    = []  #To fill the coo_matrix. 
    #     for i in self.range_internal_x:
    #         for p in range(kp1):
    #             index_p=i*(kp1)+p
    #             for q in range(kp1):
    #                 # Diagonal
    #                 rows.append(index_p)
    #                 cols.append(i*(kp1)+q)
    #                 evolE_F.append(C[p][q])
    #                 # Lower
    #                 rows.append(index_p)
    #                 cols.append((i-1)*(kp1)+q)
    #                 evolE_F.append(C_min[p][q])
    #                 # Upper
    #                 rows.append(index_p)
    #                 cols.append((i+1)*(kp1)+q)
    #                 evolE_F.append(C_plus[p][q])

    #     #Create the COO matrix
    #     self.EvolE_F_sparse_matrix=coo_matrix((evolE_F, (rows, cols)), shape=((self.N_elements+2*self.Ng)*kp1, (self.N_elements+2*self.Ng)*kp1))
    #     #Multiply by the factor 2.0/dx/eps
    #     self.EvolE_F_sparse_matrix.data*=2.0/self.dx/self.eps
    #     #Computes evolution matrices for evoling rho
    #     """ Computes the sparse matrice for the evolution of rho using the COO format"""
    #     #Invoke pre-computed matrices
    #     V_pos=self.basis.Vol-self.basis.right_right_outer
    #     V_neg=self.basis.Vol+self.basis.left_left_outer
    #     S_pos=self.basis.left_right_outer
    #     S_neg=-self.basis.right_left_outer
    #     ###############################################
    #     rows_pos, cols_pos = [], [] #coo_matrices indexes pos_matrix
    #     rows_neg, cols_neg = [], [] #coo_matrices indexes pos_matrix
    #     evol_rho_positive = []  #To fill the coo_matrix.
    #     evol_rho_negative = []  #To fill the coo_matrix.
    #     for i in self.range_internal_x:
    #         for p in range(kp1):
    #             index_p=i*(kp1)+p
    #             for q in range(kp1):
    #                 # Diagonal
    #                 rows_pos.append(index_p)
    #                 rows_neg.append(index_p)
    #                 cols_pos.append(i*(kp1)+q)
    #                 cols_neg.append(i*(kp1)+q)
    #                 evol_rho_positive.append(V_pos[p][q])
    #                 evol_rho_negative.append(V_neg[p][q])
    #                 # Lower
    #                 rows_pos.append(index_p)
    #                 cols_pos.append((i-1)*(kp1)+q)
    #                 evol_rho_positive.append(S_pos[p][q])
    #                 # Upper
    #                 rows_neg.append(index_p)
    #                 cols_neg.append((i+1)*(kp1)+q)
    #                 evol_rho_negative.append(S_neg[p][q])
    #     # Set up coo_matrices.
    #     self.Evol_rho_positive_sparse=coo_matrix((evol_rho_positive, (rows_pos, cols_pos)), shape=((self.N_elements+2*self.Ng)*kp1, (self.N_elements+2*self.Ng)*kp1))
    #     self.Evol_rho_negative_sparse=coo_matrix((evol_rho_negative, (rows_neg, cols_neg)), shape=((self.N_elements+2*self.Ng)*kp1, (self.N_elements+2*self.Ng)*kp1))
    #     # Scale them. 
    #     self.Evol_rho_positive_sparse.data*=2.0/self.dx/self.eps
    #     self.Evol_rho_negative_sparse.data*=2.0/self.dx/self.eps   
    #     ########################################################


    

    # #----------------------------------------------   
    # #Construct evolution matrix for E and F (For now this is just for the test case)
    # # @eddington is the Eddington factor. Will be precomputed elsewhere.
    # # Needs to be made a parameter later.
    # def Compute_Evol_sparse_matrix(self,eddington):
    #     """Computes the sparse matrices for evolving Er and F using the COO format"""
    #     #Quadrature nodes and weights.
    #     kp1 = self.k + 1    # Degree of the polynomial basis + 1
    #     rows, cols = [], [] #coo_matrices indexes 
    #     evolE_E, evolF_E, evolF_F = [], [], [] #To fill the coo_matrix.

    #     #Precompute the outer products of basis functions.
    #     left_left_outer   = self.basis.left_left_outer
    #     right_right_outer = self.basis.right_right_outer
    #     left_right_outer  = self.basis.left_right_outer
    #     right_left_outer  = self.basis.right_left_outer
    #     # 
    #     precomputed_weights = self.basis.precomputed_weights #Precomputed weights for the quadrature.
    #     #First fill out the diagonals. 
    #     for i in self.range_internal_x:
    #         #############################################################
    #         # Extract the coefficients for evaluation in the cell i     #
    #         #############################################################
    #         edd_coeff=np.zeros(kp1) #extracts the coefficients for evaluation.
    #         for dgr in range(kp1):
    #             index=i*(kp1)+dgr
    #             edd_coeff[dgr]=eddington[index]
    #         ############################################################
    #         edd_right=self.basis.evaluate(edd_coeff,  1.0)
    #         edd_left =self.basis.evaluate(edd_coeff, -1.0)
    #         sr_edd_right=np.sqrt(edd_right)
    #         sr_edd_left =np.sqrt(edd_left)
    #         ############################################################
    #         #Compute D,H locally:
    #         D= -(sr_edd_right*right_right_outer+sr_edd_left*left_left_outer)
    #         G= np.zeros((kp1,kp1))  
    #         # Precompute evaluate results for all points
    #         evaluate_results = np.array([self.basis.evaluate(edd_coeff, self.gx[point]) for point in range(len(self.gx))])
    #         # Compute G matrix using precomputed values
    #         for m in range(kp1):
    #             for n in range(kp1):
    #                 G[m, n] = np.sum(evaluate_results* precomputed_weights[m, n, :])
    
    #         #----------------------------------------------------------------
    #         G +=0.5*edd_left*left_left_outer - 0.5*edd_right*right_right_outer
    #         #Compute D_min, G_min locally:
    #         D_min= sr_edd_left*left_right_outer
    #         G_min= 0.5*edd_left*left_right_outer
    #         #Compute D_plus, G_plus locally:
    #         D_plus= np.sqrt(edd_right)*right_left_outer
    #         G_plus= -0.5*edd_right*right_left_outer
    #         ############################
    #         for p in range(kp1):
    #             index_p=i*(kp1)+p
    #             for q in range(kp1):
    #                 #Diagonal
    #                 index_q=i*(kp1)+q
    #                 rows.append(index_p)
    #                 cols.append(index_q)
    #                 evolE_E.append(D[p][q])
    #                 evolF_E.append(G[p][q])
    #                 evolF_F.append(D[p][q])
    #                 #Lower
    #                 index_q=(i-1)*(kp1)+q
    #                 rows.append(index_p)
    #                 cols.append(index_q)
    #                 evolE_E.append(D_min[p][q])
    #                 evolF_E.append(G_min[p][q])
    #                 evolF_F.append(D_min[p][q]) 
    #                 #Upper
    #                 index_q=(i+1)*(kp1)+q
    #                 rows.append(index_p)
    #                 cols.append(index_q)
    #                 evolE_E.append(D_plus[p][q])
    #                 evolF_E.append(G_plus[p][q])
    #                 evolF_F.append(D_plus[p][q])

    #     #Create the COO matrix 
    #     self.EvolE_E_sparse_matrix=coo_matrix((evolE_E, (rows, cols)), shape=((self.N_elements+2*self.Ng)*(self.k + 1), (self.N_elements+2*self.Ng)*(self.k + 1)))
    #     ###################################
    #     self.EvolF_E_sparse_matrix=coo_matrix((evolF_E, (rows, cols)), shape=((self.N_elements+2*self.Ng)*(self.k + 1), (self.N_elements+2*self.Ng)*(self.k + 1)))
    #     self.EvolF_F_sparse_matrix=coo_matrix((evolF_F, (rows, cols)), shape=((self.N_elements+2*self.Ng)*(self.k + 1), (self.N_elements+2*self.Ng)*(self.k + 1)))
    #     ##################################
    #     #Multiply by the factor 2.0/dx/eps
    #     self.EvolE_E_sparse_matrix.data*=2.0/self.dx/self.eps
    #     self.EvolF_E_sparse_matrix.data*=2.0/self.dx/self.eps
    #     self.EvolF_F_sparse_matrix.data*=2.0/self.dx/self.eps
    
    # # Computes residuals for the energy and flux.
    # def Compute_Residuals_Er_and_F(self, eddington, Er, F):
    #         """Computes the residuals for Er and F."""
    #         # Compute the evolution sparse matrices if not already done
    #         self.Compute_Evol_sparse_matrix(eddington)
            
    #         # Compute residuals
    #         residual_Er = self.EvolE_F_sparse_matrix.dot(F) + self.EvolE_E_sparse_matrix.dot(Er)
    #         residual_F = self.EvolF_E_sparse_matrix.dot(Er) + self.EvolF_F_sparse_matrix.dot(F)
            
    #         return residual_Er, residual_F
    
    #----------------------------------------------
    # Computes the discrete gradient for general 
    # function in the finite element space.
    #----------------------------------------------
    def discrete_gradient(self, W):
        """Computes the discrete gradient of a function in the finite element space"""
        gradient = self.Diff_matrix.dot(W) #Compute the discrete gradient.

        return gradient 
    # #------------------------------------------------
    # # Computes discrete gradient for a product of DG
    # # functions.
    # #------------------------------------------------
    # # First let us compute the L2 projection of the product of two DG functions.
    # # @V and @W are the coefficients of the DG functions.
    # # ###############################################
    # def L2_projection_product(self, V,W):
    #     """Computes the L2 projection of a product of two functions in the finite element basis"""
    #     kp1 =self.k+1 
    #     Project_VW = np.zeros((self.N_elements+2*self.Ng)*(self.k + 1))
    #     # Perform integral calculations
    #     for i in self.range_x: # Loop over the elements
    #         v_coeff=V[i*(kp1):(i+1)*(kp1)] #extracts the coefficients for evaluation locally.
    #         w_coeff=W[i*(kp1):(i+1)*(kp1)] #extracts the coefficients for evaluation locally.          
    #         #evaluating the function at the quadrature points.
    #         vw_evaluated= np.array([self.basis.evaluate(v_coeff, gp)*self.basis.evaluate(w_coeff,gp) for gp in self.gx])
    #         #vw_evaluated=self.basis.evaluate(v_coeff, self.gx)*self.basis.evaluate(w_coeff, self.gx) # evaluate the function at the quadrature points
    #         for l in range(kp1):
    #             index=i*(kp1)+l
    #             Project_VW[index] = np.sum(vw_evaluated * self.basis_at_gauss[l]  * self.wx)

    #     return Project_VW
    # #-----------------------------------------------
    # def discrete_gradient_product(self, V,W):
    #     """Computes the discrete gradient of a product of DG functions"""
    #     Product = self.L2_projection_product(V,W)
    #     #Compute the discrete gradient.
    #     gradient = self.Diff_matrix.dot(Product)
    #     return gradient
    
    #  #------------------------------------------------
    # # Computes discrete gradient for a quotient of DG
    # # functions.
    # #------------------------------------------------
    # # First let us compute the L2 projection of the quotient of two DG functions.
    # # @V and @W are the coefficients of the DG functions.
    # # ###############################################
    # def L2_projection_quotient(self, V,W):
    #     """Computes the L2 projection of a quotient of two functions in the finite element basis"""
    #     kp1 =self.k+1 
    #     Project_VoverW = np.zeros((self.N_elements+2*self.Ng)*(self.k + 1))
    #     # Perform integral calculations
    #     for i in self.range_x: # Loop over the elements
    #         v_coeff=V[i*(kp1):(i+1)*(kp1)] #extracts the coefficients for evaluation locally.
    #         w_coeff=W[i*(kp1):(i+1)*(kp1)] #extracts the coefficients for evaluation locally.          
    #         #evaluating the function at the quadrature points.
    #         vw_evaluated= np.array([self.basis.evaluate(v_coeff, gp)/self.basis.evaluate(w_coeff,gp) for gp in self.gx])
    #         #vw_evaluated=self.basis.evaluate(v_coeff, self.gx)*self.basis.evaluate(w_coeff, self.gx) # evaluate the function at the quadrature points
    #         for l in range(kp1):
    #             index=i*(kp1)+l
    #             Project_VoverW[index] = np.sum(vw_evaluated * self.basis_at_gauss[l]  * self.wx)

    #     return Project_VoverW
    # #-----------------------------------------------
    # def discrete_gradient_quotient(self, V,W):
    #     """Computes the discrete gradient of a product of DG functions"""
    #     Quotient = self.L2_projection_quotient(V,W)
    #     #Compute the discrete gradient.
    #     gradient = self.Diff_matrix.dot(Quotient)
    #     return gradient
    
    # #------------------------------------------------
    # #@Compute the source term for the right hand side of the kinetic equation.
    # # for each Gauss point and weight $\mu^j$.
    # def Compute_rho_Source(self, mu, rho, eddington, E_r, F):
    #     kp1 = self.k + 1
    #     RHS_Source = np.zeros((self.N_elements + 2 * self.Ng) * kp1)
        
    #     # Compute the discrete gradients
    #     grad_E = self.discrete_gradient(E_r)
    #     grad_F = self.discrete_gradient(F)
        
    #     # Compute the discrete gradient of the quotient
    #     grad_F_over_E = self.discrete_gradient_quotient(F,E_r)
        
    #     # Compute the discrete gradient of the product
    #     grad_Edd_times_E = self.discrete_gradient_product(eddington, E_r)
        
    #     # Compute the source term for each Gauss point and weight $\mu^j$.
    #     for i in self.range_internal_x:
    #         # Extract the coefficients for evaluation locally.
    #         rho_coeff = rho[i * kp1:(i + 1) * kp1]
    #         E_r_coeff = E_r[i * kp1:(i + 1) * kp1]
    #         F_coeff = F[i * kp1:(i + 1) * kp1]
    #         grad_E_coeff = grad_E[i * kp1:(i + 1) * kp1]
    #         grad_F_coeff = grad_F[i * kp1:(i + 1) * kp1]
    #         grad_Edd_times_E_coeff = grad_Edd_times_E[i * kp1:(i + 1) * kp1]
            
    #         # Evaluate the functions at the quadrature points.
    #         rho_eval = np.array([self.basis.evaluate(rho_coeff, gp) for gp in self.gx])
    #         E_r_eval = np.array([self.basis.evaluate(E_r_coeff, gp) for gp in self.gx])
    #         F_eval = np.array([self.basis.evaluate(F_coeff, gp) for gp in self.gx])
    #         grad_E_eval = np.array([self.basis.evaluate(grad_E_coeff, gp) for gp in self.gx])
    #         grad_F_eval = np.array([self.basis.evaluate(grad_F_coeff, gp) for gp in self.gx])
    #         grad_Edd_times_E_eval = np.array([self.basis.evaluate(grad_Edd_times_E_coeff, gp) for gp in self.gx])
            
    #         # Compute the RHS evaluation
    #         RHS_eval = (rho_eval * (mu * grad_E_eval - grad_F_eval) / E_r_eval +1.5 * mu * (mu * F_eval * grad_E_eval / (E_r_eval ** 2) -
    #                                 grad_Edd_times_E_eval / E_r_eval))
            
    #         for p in range(kp1):
    #             index = i * kp1 + p
    #             RHS_Source[index] = np.sum(RHS_eval * self.basis_at_gauss[p] * self.wx)
        
    #     # Add the gradient of the quotient term
    #     RHS_Source += 1.5 * mu * mu * grad_F_over_E
    #     RHS_Source *= -1.0 / self.eps
        
    #     return RHS_Source
    # # Alternative version of Compute_rho_Source, that do not projects quotient and product of DG functions.
    # def Compute_rho_Source_alt(self, mu, rho, eddington, E_r, F):
    #     kp1 = self.k + 1
    #     RHS_Source = np.zeros((self.N_elements + 2 * self.Ng) * kp1)
        
    #     # Compute the discrete gradients
    #     grad_E = self.discrete_gradient(E_r)
    #     grad_F = self.discrete_gradient(F)
    #     grad_Edd = self.discrete_gradient(eddington)
    #     # Compute the source term for each Gauss point and weight $\mu^j$.
    #     for i in self.range_internal_x:
    #         # Extract the coefficients for evaluation locally.
    #         rho_coeff = rho[i * kp1:(i + 1) * kp1]
    #         E_r_coeff = E_r[i * kp1:(i + 1) * kp1]
    #         F_coeff = F[i * kp1:(i + 1) * kp1]
    #         Edd_coeff = eddington[i * kp1:(i + 1) * kp1]
    #         grad_E_coeff = grad_E[i * kp1:(i + 1) * kp1]
    #         grad_F_coeff = grad_F[i * kp1:(i + 1) * kp1]
    #         grad_Edd_coeff = grad_Edd[i * kp1:(i + 1) * kp1]
    #         # Evaluate the functions at the quadrature points.
    #         rho_eval = np.array([self.basis.evaluate(rho_coeff, gp) for gp in self.gx])
    #         E_r_eval = np.array([self.basis.evaluate(E_r_coeff, gp) for gp in self.gx])
    #         F_eval = np.array([self.basis.evaluate(F_coeff, gp) for gp in self.gx])
    #         Edd_eval = np.array([self.basis.evaluate(Edd_coeff, gp) for gp in self.gx])
    #         grad_E_eval = np.array([self.basis.evaluate(grad_E_coeff, gp) for gp in self.gx])
    #         grad_F_eval = np.array([self.basis.evaluate(grad_F_coeff, gp) for gp in self.gx])
    #         grad_Edd_eval = np.array([self.basis.evaluate(grad_Edd_coeff, gp) for gp in self.gx])
    #         # Compute the RHS evaluation
    #         RHS_eval = rho_eval * (mu * grad_E_eval - grad_F_eval) / E_r_eval +1.5 * mu * (mu * F_eval * grad_E_eval / (E_r_eval ** 2)
    #                     - grad_Edd_eval-Edd_eval*(grad_E_eval / E_r_eval)+mu*(E_r_eval*grad_F_eval-grad_E_eval*F_eval)/(E_r_eval**2))
            
    #         for p in range(kp1):
    #             index = i * kp1 + p
    #             RHS_Source[index] = np.sum(RHS_eval * self.basis_at_gauss[p] * self.wx)
        
    #     # Scale the RHS_Source
    #     RHS_Source *= -1.0 / self.eps
        
    #     return RHS_Source
    # #--------------------------------------------------
    # # Computes the residual for rho for time evolution.
    # # -------------------------------------------------    
    # def Compute_Residual_rho(self, rho, eddington, E_r, F):
    #     """Computes the residual for rho."""
    #     residual_rho = np.zeros((self.Number_Of_Quad_Points,(self.N_elements + 2 * self.Ng) * (self.k + 1)))
    #     # Eddington factor is precomputed.
    #     for b in range(self.Number_Of_Quad_Points):
    #         # Compute the source term for the right hand side of the kinetic equation.
    #         #source_term = self.Compute_rho_Source_alt(self.mu[b], rho[b,:], eddington, E_r, F)
    #         if self.mu[b] > 0:  
    #             residual_rho[b,:] = self.Evol_rho_positive_sparse.dot(self.mu[b]*rho[b,:]) #+ source_term
    #         elif self.mu[b] < 0:
    #             residual_rho[b,:] = self.Evol_rho_negative_sparse.dot(self.mu[b]*rho[b,:]) #+ source_term
    #         #else:
    #             #residual_rho[b,:] = source_term   
    #     return residual_rho