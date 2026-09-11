import numpy as np

class Quadrature:
    """
    Constructs the quadrature class for the discrete ordinates method.
    We are going to use a double-Gauss quadrature.
    """
    def __init__(self, N_mu):
        self.N_mu = N_mu 
        # Compute the quadrature points and weights using Gauss-Legendre quadrature.
        self.mu, self.w   = self.Construct_Double_Gauss_Q()
        # Initialize matrices used for computing moments and projections 

        self.C, self.Proj = self.Initialize_Matrices()
    # Constructs the double Gauss quadrature with N_mu/2 nodes in each half.
    def Construct_Double_Gauss_Q(self):
        if (self.N_mu % 2) != 0:
            raise ValueError(f"Double-Gauss quadrature requires an even N_mu, got N_mu={self.N_mu}.")
        else:
            mu_0, w_0 = np.polynomial.legendre.leggauss(int(0.5*self.N_mu)) 
            mu_pos = (mu_0+1.0)/2.0
            mu_neg = -mu_pos
            mu = np.concatenate([mu_neg,mu_pos])
            w  = np.concatenate([0.5*w_0,0.5*w_0])
            return mu, w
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
    def Eddington_Factor(self,rho):
        weights = self.w*self.mu**2
        return weights @ rho
    
    #===================================================
    # Integration in angle functionalities
    #===================================================
    def integrate_angle(self,V):
        return self.w @ V
    # Integrating over half the interval of angles, either positive or negative.
    def integrate_half_angle(self,rho,sign):
        mask  = self.mu >=0 if sign == 1 else self.mu < 0        
        zero_moment = self.w[mask] @ rho[mask]
        first_moment = self.w[mask] @ (self.mu[mask] * rho[mask])
        return zero_moment, first_moment

    def integrate_negative_angle(self,rho):
        return self.integrate_half_angle(rho, -1)

    def integrate_positive_angle(self,rho):
        return self.integrate_half_angle(rho, 1)
    #Computes Eddington Factor.
    #===================================================
    def Eddington_Factor(self,rho):
        weights = self.w*self.mu**2
        return weights @ rho
    
    # Computes the Eddington factor at the boundary using the left and right value of the densities.
    def Eddington_Factor_Boundary(self,rho_left,rho_right):
        # rho_left takes the positive angles and rho_right takes the negative angles.
        mask_pos   = self.mu >= 0
        mask_neg   = self.mu < 0
        squared_mu = self.mu**2
        weights_left  = np.zeros(self.N_mu)
        weights_right = np.zeros(self.N_mu)
        # Compute the weights for the left and right densities based on the sign of mu.
        weights_left[mask_pos]  = self.w[mask_pos]*squared_mu[mask_pos]
        weights_right[mask_neg] = self.w[mask_neg]*squared_mu[mask_neg]
        # Compute the Eddington factor as a weighted sum of the left and right weights.
        return weights_left @ rho_left + weights_right @ rho_right
    
    def Enforce_Moments(self, rho, target):
        """
        Returns a corrected version of rho whose zeroth and first moments
        (as computed by Compute_Moments) exactly equal `target = [E_target, F_target]`.
        Uses the minimum weighted-norm correction, consistent with Project_Residual.
        """
        Omega_inv     = np.diag(1.0 / self.w)
        gram_matrix   = self.C @ Omega_inv @ self.C.T
        correction_map = Omega_inv @ self.C.T @ np.linalg.inv(gram_matrix)  # (N_mu, 2)
        current_moments = self.C @ rho
        return rho + correction_map @ (np.asarray(target) - current_moments)
