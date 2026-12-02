import numpy as np
from scipy.optimize import root
from scipy import sparse
from Mesh import Mesh 
# This class constructs the functions to handle the staggered finite volume methods.
# It contains functionality to interpolate a function at the cell center and/or faces of the cells.


class StaggeredFV:
    def __init__(self, quadrature, mesh):
        self.quadrature    = quadrature
        self.mesh          = mesh
        self.Nz            = self.mesh.Nz 
        self.N_faces       = self.mesh.N_faces
        self.dz            = self.mesh.dz  
        self.z_cell        = self.mesh.z_cell
        self.z_face        = self.mesh.z_face
        self.D_faces       = None                #This computes the finite differences of quant. in faces
        self.D_cells       = None                #This computes the finite differences of quant. in cells.
        self.Construct_D_matrices()              #Construct the differentiation matrices
    # Construct the matrix that differentiates d(VW)/dz for quantities  (Assuming periodic BC)
    # defined on the center cells.
    def Construct_D_weight(self, V):
        " Construct D_F"
        # V will be the Eddington factor that is defined on the cell centers.
        idz_cell = np.arange(1, self.Nz)
        row_D    = np.concatenate((idz_cell, idz_cell))
        col_D    = np.concatenate((idz_cell, idz_cell-1))
        data_D   = np.concatenate((V[idz_cell], -V[idz_cell-1]))/self.dz
        D_weight = sparse.coo_matrix((data_D, (row_D, col_D)), shape=(self.N_faces, self.Nz)).tocsr()
        return D_weight
    # Construct the matrix that differentiates quantities in the faces. 
    def Construct_D_matrices(self):
        idz         = np.arange(self.Nz)
        row         = np.tile(idz, 2)
        col         = np.concatenate((idz, idz + 1))
        data        = np.repeat([-1, 1], self.mesh.Nz)/self.dz
        self.D_faces= sparse.coo_matrix((data, (row, col)), shape=(self.Nz, self.N_faces)).tocsr()
        self.D_cells= self.Construct_D_weight(np.ones_like(self.z_cell))
    # Interpolate a function at the cell center of the cells.
    # This will be used for initialization of:
    # *energy Er.
    # *temperature T.
    # *conditional distribution at each gauss point.
    def Interpolate_In_Cell(self, func):
        # Evaluate the function at the cell center of the cells.
        f_h= func(self.z_cell)
        return f_h
    # Interpolate a function at the face value of the cells. 
    # This will be used for initialization of the flux F.
    def Interpolate_On_Face(self, func):
        # Evaluate the function at the face values of the cells.
        f_h = func(self.z_face)
        return f_h
   #========================================
    # Takes as a parameter a quantity that is defined on the faces
    # and computes its finite difference. It is defined on the interior of the 
    # mesh,
    def grad_face(self,V):
        dVdz  = self.D_faces @ V# Compute derivate of the flux F at the cell centers.
        return dVdz
    #===================================================
    # Takes as a parameter two quantities V and W and  that are 
    # defined on the interior cells and computes d(VW)/dz 
    # It is defined on the faces of the mesh. FOR NOW WE ARE ASSUMING PERIODIC BC
    #========================================
    def grad_int(self,W, W_L, W_R):
        dWdz     = self.D_cells @ W 
        dWdz[0]    = 2.0*(W[0]-W_L)/self.dz
        dWdz[-1]   = 2.0*(W_R-W[-1])/self.dz
        return dWdz
    #===================================================
    # Slope-limited gradients.
    #===================================================
        #===================================================
    # Slope-limited gradients.
    #===================================================
    @staticmethod
    def limited_extrapolation_Er(a, b):
        """a = boundary cell, b = next cell inward.
        Linear extrapolation a + (a-b)/2 to the boundary face, with the slope
        limited relative to a, so the result is always in [a/2, 3a/2]."""
        d   = a - b
        phi = 1.0 if abs(d) <= abs(a) else abs(a)/abs(d)
        return a + 0.5*phi*d

    @staticmethod
    def minmod(a, b):
        """Two-argument minmod: smaller-magnitude value if a,b share sign, else 0."""
        same_sign = (a * b) > 0
        return np.where(same_sign, np.where(np.abs(a) < np.abs(b), a, b), 0.0)
    
    
    def grad_int_limited(self, W, W_L, W_R):
        """Same as grad_int, but interior face-gradients are minmod-limited
        against their immediate left/right neighboring face-gradients."""
        dWdz = self.grad_int(W, W_L, W_R)
        limited = dWdz.copy()
        if len(dWdz) >= 3:
            left   = dWdz[:-2]
            center = dWdz[1:-1]
            right  = dWdz[2:]
            limited[1:-1] = self.minmod(self.minmod(center, left), right)
        return limited

    def grad_cell_limited(self, W, W_L, W_R, theta=2.0, rel_tol=1e-8, return_mask=False):
            """Cell-centred limited slope of W, generalized minmod family:

                s_lim = minmod(s, theta*D-, theta*D+),   1 <= theta <= 2,

            with s = (D- + D+)/2 the central slope and D-, D+ the one-sided differences
            (boundary cells use the boundary value at half a cell distance).

            Activation criterion: the limiter acts only in "troubled" cells, where the
            limited slope differs from the central one,
                |s_lim - s| > rel_tol * max(|s|, |D+| + |D-|)
            i.e. where |s| > theta*min(|D-|,|D+|) or D-, D+ have opposite signs.
            Everywhere else the central slope s is returned unchanged. The test is relative,
            so it works for W ~ 1e-15.
                theta = 2 : monotonized central (MC) limiter; troubled cells are only those
                            where D-, D+ differ by more than a factor 3, or extrema.
                theta = 1 : classical minmod, minmod(D-, D+); troubled wherever W is not
                            locally linear (most restrictive member of the family).
            For W > 0 the limited slope satisfies |s_lim|*dz/W <= theta (2*theta in the
            boundary cells).

            return_mask=True also returns the boolean array of troubled cells (diagnostics).
            """
            if not (1.0 <= theta <= 2.0):
                raise ValueError(f"theta must be in [1, 2], got {theta}")
            dz = self.dz
            Dm = np.empty_like(W)
            Dp = np.empty_like(W)
            Dm[1:]  = (W[1:] - W[:-1]) / dz
            Dm[0]   = 2.0 * (W[0] - W_L) / dz
            Dp[:-1] = (W[1:] - W[:-1]) / dz
            Dp[-1]  = 2.0 * (W_R - W[-1]) / dz
            s     = 0.5 * (Dm + Dp)                                        # central slope
            s_lim = self.minmod(self.minmod(s, theta * Dp), theta * Dm)    # limited slope
            troubled = np.abs(s_lim - s) > rel_tol * np.maximum(np.abs(s), np.abs(Dp) + np.abs(Dm))
            slope = np.where(troubled, s_lim, s)                           # limit only troubled cells
            return (slope, troubled) if return_mask else slope


    #===================================================
    # Other functionality here.
    #===================================================
    def L2_norm_center(self, V):
         norm = np.sqrt(np.sum(V**2)*self.dz)
         return norm


  