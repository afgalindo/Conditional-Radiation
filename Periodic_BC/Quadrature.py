import numpy as np

class Quadrature:
    """
    Constructs the quadrature class for the discrete ordinates method.
    """
    def __init__(self, N_mu):
        self.N_mu = N_mu 
        # Compute the quadrature points and weights using Gauss-Legendre quadrature.
        self.mu, self.w   = np.polynomial.legendre.leggauss(self.N_mu) 

        # Initialize matrices used for computing moments and projections 

        self.C, self.Proj = self.Initialize_Matrices()
    
    def Initialize_Matrices(self):
        """
        Computes matrices C and Proj that allows us to compute the moments
        and the projection matrix to the kernel of a matrix. 
        To be used to enforce conservation of the 0th and 1st moments.
        """
        C = np.zeros((2, self.N_mu))
        
        # Fill C: Zeroth and First moments
        C[0, :] = self.w
        C[1, :] = self.w * self.mu


        Omega_inv = np.diag(1.0 / self.w)
 
        identity = np.eye(self.N_mu)
        
        # Core projection logic: P = I - Omega_inv @ C.T @ (C @ Omega_inv @ C.T)^-1 @ C
        gram_matrix = C @ Omega_inv @ C.T
        projection = identity - Omega_inv @ (C.T @ (np.linalg.inv(gram_matrix) @ C))
        
        return C, projection
    
    
    def Compute_Moments(self, rho):
        """
        Computes the moments of a given distribution
        """

        return self.C @ rho

    def Project_Residual(self, dL):
        """
        Projects dL to the kernel of the constraint matrix.
        """
        return self.Proj @ dL
    
    #Computes Eddington Factor.
    #===================================================
    def Eddington_Factor_Periodic(self,rho):
        weights = self.w*self.mu**2
        return weights @ rho
    
    # Integration in angle
    #===================================================
    def integrate_angle(self,V):
        return np.sum(self.w*V)
        