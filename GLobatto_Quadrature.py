import numpy as np

class GLobatto_Quadrature:
    """
    Gauss-Lobatto quadrature on the interval [-0.5, 0.5].
    Supports N_quad = 2 to 6.
    Will be used for discretization on the physical space x.
    Nodal points for the DG method.
    """

    def __init__(self, N_quad):
        self.N_quad = N_quad
        self.g = None  # Quadrature nodes (abscissas)
        self.w = None  # Quadrature weights
        self.construct_quad()

    def construct_quad(self):
        if self.N_quad == 2:
            self.w = np.array([1.0, 1.0]) / 2.0
            self.g = np.array([-1.0, 1.0]) / 2.0

        elif self.N_quad == 3:
            self.w = np.array([1.0/3.0, 4.0/3.0, 1.0/3.0]) / 2.0
            self.g = np.array([-1.0, 0.0, 1.0]) / 2.0

        elif self.N_quad == 4:
            self.w = np.array([1.0/6.0, 5.0/6.0, 5.0/6.0, 1.0/6.0]) / 2.0
            self.g = np.array([-1.0, -np.sqrt(1/5), np.sqrt(1/5), 1.0]) / 2.0

        elif self.N_quad == 5:
            self.w = np.array([0.1, 49.0/90.0, 32.0/45.0, 49.0/90.0, 0.1]) / 2.0
            self.g = np.array([-1.0, -np.sqrt(3.0/7.0), 0.0, np.sqrt(3.0/7.0), 1.0]) / 2.0

        elif self.N_quad == 6:
            sqrt7 = np.sqrt(7.0)
            a = np.sqrt(1.0/3.0 + 2.0*sqrt7/21.0)
            b = np.sqrt(1.0/3.0 - 2.0*sqrt7/21.0)
            self.w = np.array([
                1.0/15.0,
                (14.0 - sqrt7) / 30.0,
                (14.0 + sqrt7) / 30.0,
                (14.0 + sqrt7) / 30.0,
                (14.0 - sqrt7) / 30.0,
                1.0/15.0
            ]) / 2.0
            self.g = np.array([
                -1.0, -a, -b, b, a, 1.0
            ]) / 2.0

        else:
            raise ValueError(f"N_quad = {self.N_quad} not supported. Choose N_quad in [2, 3, 4, 5, 6].")

    def return_quadrature(self):
        """Return quadrature points and weights on [-0.5, 0.5]."""
        return self.g, self.w
