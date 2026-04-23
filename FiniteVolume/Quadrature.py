import numpy as np
# Constructs the quadrature class for the discrete ordinates method.


class Quadrature:
    def __init__(self,  N_mu):
        self.N_mu        = N_mu # Number of discrete ordinates.   
        self.mu, self.w  = np.polynomial.legendre.leggauss(self.N_mu) # Compute the quadrature points and weights using Gauss-Legendre quadrature.
        

  