# This is for the Su-Olson Problem. Boundary Conditions are Reflecting
# at the left boundary and Marshak (vacuum) at the right boundary.
#
# Material unknown: V = T^4 (not T).  With c_v = 4 T^3 (Su-Olson, eps_SO = 4a/alpha = 1)
#     c_v dT/dt = d(T^4)/dt = dV/dt,
# so the material equation  dV/dt = sigma/eps^2 (E_r - V)  is LINEAR in V and is solved exactly.
#
# External source S(z,t) (Su-Olson: S = 1/(2 x0) for |z| < x0, t <= tau0, 0 otherwise):
#   * E_r equation : + S
#   * F   equation : nothing  (isotropic source, int mu S/2 dmu = 0)
#   * V   equation : nothing
#   * rho equation : S (1/2 - rho)/E_r, i.e.  sigma V -> sigma V + eps^2 S  in Sigma_1, Sigma_2
#
# Optional isotropic scattering sigma_s (Su-Olson c_a < 1: sigma = c_a, sigma_s = 1 - c_a), kinetic term
# (sigma_s/eps)(E_r/2 - f):
#   * E_r and V equations : nothing (scattering conserves energy and does not heat)
#   * F equation          : total opacity sigma + sigma_s
#   * rho equation        : sigma_s/eps^2 (1/2 - rho), i.e.  emission -> emission + sigma_s E_r  in Sigma_1, Sigma_2
import numpy as np
import pdb
from types import SimpleNamespace
from scipy import sparse
from scipy.sparse.linalg import spsolve


class TimeIntegration_Implicit:
    def __init__(self, quadrature, mesh, staggered_fv, epsilon, Cv, T_incoming, T_initial, sigma,
                 source=None, sigma_s=None):
        self.quadrature   = quadrature
        self.mu           = self.quadrature.mu
        self.N_mu         = quadrature.N_mu
        self.mesh         = mesh
        self.Nz           = mesh.Nz
        self.N_faces      = mesh.N_faces
        self.z            = self.mesh.z_cell
        self.idz          = self.mesh.idz
        self.z_cell_ext   = self.mesh.z_cell_ext
        self.dz           = self.mesh.dz
        self.staggered_fv = staggered_fv
        self.eps          = epsilon
        self.Cv           = Cv                      # not used: c_v = 4T^3 makes the V equation coefficient 1
        self.sigma        = sigma                   # absorption opacity sigma(z, V)
        self.sigma_s      = sigma_s if sigma_s is not None else (lambda z, V: np.zeros_like(z))   # scattering
        self.V_in         = T_incoming**4           # boundary data enter only through T^4 = V
        self.V_0          = T_initial**4
        self.D_E          = self.staggered_fv.D_faces/self.eps
        self.nonlinear_solver_tol = 1e-12
        self.abs_tol              = 1e-12
        # external source: source(z, t) -> array on the cells; None = no source
        self.source       = source
        self.S            = np.zeros(self.Nz)
        self.Edd_range    = (np.inf, -np.inf)       # diagnostic: range of the Eddington factor over the run

    def set_time(self, t_new):
        """Evaluate the source at the new time level (call before every step: backward Euler)."""
        self.S = np.zeros(self.Nz) if self.source is None else np.asarray(self.source(self.z, t_new), float)

    def make_BC(self, rho_L, rho_R, E_L, E_R, F_L, F_R, Edd_L, Edd_R):
        return SimpleNamespace(rho_L=rho_L, rho_R=rho_R, E_L=E_L, E_R=E_R,
                               F_L=F_L, F_R=F_R, Edd_L=Edd_L, Edd_R=Edd_R)

    def compute_dt(self, V, current_time, Time):
        dt = self.dz**2
        if current_time + dt > Time:
            dt = Time - current_time
        return dt

    def L2_norm_angle_space(self, rho):
        quad_rho = [np.sum(rho[m, :]**2)*self.dz for m in range(self.N_mu)]
        return np.sqrt(self.quadrature.integrate_angle(quad_rho))

    def Compute_Indicator(self, rho_new, Er_new, V_new, rho_old, Er_old, V_old):
        res_rho = self.L2_norm_angle_space(rho_new-rho_old)
        res_Er  = self.staggered_fv.L2_norm_center(Er_new-Er_old)
        res_V   = self.staggered_fv.L2_norm_center(V_new-V_old)
        return np.sqrt(res_rho**2+res_Er**2+res_V**2)

    def Invariance_Conservation(self, rho, rho_prev):
        dL  = rho-rho_prev
        dL  = self.quadrature.Project_Residual(dL)
        rho = rho_prev+dL
        return rho

    def construct_sparse_M_D(self, Edd, V, dt):
        idz          = np.arange(self.Nz)
        sigma_V      = self.sigma(self.z, V)                         # absorption: E_r and V equations
        sigma_t      = sigma_V + self.sigma_s(self.z, V)             # total: F equation
        sigma_half   = np.zeros(self.N_faces)
        #sigma_half[1:-1] = 0.5*(sigma_t[:-1]+sigma_t[1:])          # Regular average
        sigma_half[1:-1] = 2.0/(1/sigma_t[:-1]+1/sigma_t[1:])        # Harmonic mean
        data_E = 1.0/dt + sigma_V/self.eps**2
        M_E = sparse.coo_matrix((data_E, (idz, idz)), shape=(self.Nz, self.Nz)).tocsr()
        data_V = sigma_V/self.eps**2
        M_V = sparse.coo_matrix((data_V, (idz, idz)), shape=(self.Nz, self.Nz)).tocsr()
        data_F = np.zeros(self.N_faces)
        data_F[0]    = 1.0
        data_F[-1]   = 1.0
        data_F[1:-1] = 1.0/dt + sigma_half[1:-1]/self.eps**2
        M_F = sparse.coo_matrix((data_F, (range(self.N_faces), range(self.N_faces))),
                                shape=(self.N_faces, self.N_faces)).tocsr()
        D_F = self.staggered_fv.Construct_D_weight(Edd)/self.eps
        return M_E, M_F, M_V, D_F

    def compute_source(self, E, F, V, dt):
        q_E       = E/dt + self.S                   # external source in the E_r equation
        q_F       = np.zeros(self.N_faces)
        q_F[0]    = F[0]
        q_F[-1]   = F[-1]
        q_F[1:-1] = F[1:-1]/dt                      # no source in F (isotropic S)
        q_V       = V/dt                            # c_v dT/dt = dV/dt  (c_v = 4T^3)
        return q_E, q_F, q_V

    def update_source_F(self, q_F, F_L, F_R):
        q_F[0]  = F_L
        q_F[-1] = F_R
        return q_F

    def solve_V(self, M_V, E_new, V_old, q_V, dt):
        # (V - V^n)/dt = sigma/eps^2 (E - V)  ->  exact, linear in V
        sigma_V = self.sigma(self.z, V_old)
        rhs     = M_V @ E_new + q_V
        return rhs/(1.0/dt + sigma_V/self.eps**2)

    def moment_temp_iteration(self, M_E, M_F, M_V, D_F, V_old, q_E, q_F, q_V, dt):
        # Schur complement: eliminate F (M_F diagonal) and V (exactly, V = a E + dt*a*q_V/...)
        sigma    = self.sigma(self.z, V_old)
        M_F_inv  = sparse.diags(1.0/M_F.diagonal(), format='csr')
        A        = sparse.diags(dt*sigma/(self.eps**2 + dt*sigma))   # a = s/(1/dt + s), s = sigma/eps^2
        S_mat    = (M_E - self.D_E @ M_F_inv @ D_F - A @ M_V).tocsc()
        rhs      = q_E - self.D_E @ M_F_inv @ q_F + A @ q_V           # q_E already contains + S
        E_new    = spsolve(S_mat, rhs)
        F_new    = M_F_inv @ (q_F - D_F @ E_new)
        V_new    = self.solve_V(M_V, E_new, V_old, q_V, dt)
        return E_new, F_new, V_new

    def Backward_Euler_moment_temperature(self, Edd_old, Er, V, q_E, q_F, q_V, dt):
        # The (E_r, F, V) system is linear for fixed Eddington factor (sigma constant, c_v = 4T^3):
        # one solve is exact, no inner nonlinear iteration is needed.
        M_E, M_F, M_V, D_F = self.construct_sparse_M_D(Edd_old, V, dt)
        return self.moment_temp_iteration(M_E, M_F, M_V, D_F, V, q_E, q_F, q_V, dt)

    def Semi_Lagrangian_Implicit(self, rho, Edd, Er, F, V, V_old, dt, bc):
        rho_next   = np.zeros_like(rho)
        rho_       = np.zeros_like(rho)
        z_cell     = self.mesh.z_cell
        z_face     = self.mesh.z_face
        dEdd_Erdz  = self.staggered_fv.grad_int(Edd*Er, bc.Edd_L*bc.E_L, bc.Edd_R*bc.E_R)
        dFdz       = self.staggered_fv.grad_face(F)
        sig_       = self.sigma(self.z, V_old)
        emis       = sig_*V + self.eps**2*self.S + self.sigma_s(self.z, V_old)*Er   # emission + source + scattering
        dErdz_     = self.staggered_fv.grad_cell_limited(Er, bc.E_L, bc.E_R)   # PATCH 1: cell-slope limiter
        dEdd_Erdz_ = np.interp(z_cell, z_face, dEdd_Erdz)
        Er_tim_eps = self.eps*Er
        for m in range(self.N_mu):
            velocity    = self.mu[m]/self.eps
            z_departure = z_cell - velocity*dt
            if self.mu[m] >= 0:
                rho_extended    = np.concatenate(([bc.rho_L[m]], rho[m, :]))
                ind_bc          = z_departure < self.mesh.left_boundary
                ind_int         = z_departure >= self.mesh.left_boundary
                rho_[m, ind_bc]  = bc.rho_L[m]
                rho_[m, ind_int] = np.interp(z_departure[ind_int], self.mesh.z_left_ext, rho_extended)
            else:
                rho_extended    = np.concatenate((rho[m, :], [bc.rho_R[m]]))
                ind_bc          = z_departure > self.mesh.right_boundary
                ind_int         = z_departure <= self.mesh.right_boundary
                rho_[m, ind_bc]  = bc.rho_R[m]
                rho_[m, ind_int] = np.interp(z_departure[ind_int], self.mesh.z_right_ext, rho_extended)
            Sigma_1 = ((dFdz - self.mu[m]*dErdz_) - emis/self.eps)/Er_tim_eps
            Sigma_2 = (0.5*emis/self.eps + 1.5*self.mu[m]*(dEdd_Erdz_ - self.mu[m]*dFdz))/Er_tim_eps
            rho_next[m, :] = (rho_[m, :] + dt*Sigma_2)/(1.0 - dt*Sigma_1)
        return rho_next

    def Compute_Su_Olson_BC(self, rho, Er):
        n = self.N_mu
        mirror = np.r_[np.arange(n//2, n), np.arange(0, n//2)]      # mu[mirror[m]] = -mu[m]
        # ---- left, x = 0: reflecting, f_in(mu) = f_out(-mu), f_out = E_r,pl rho_pl (mu < 0)
        rho_pl = 1.5*rho[:, 0] - 0.5*rho[:, 1]
        #Er_pl  = 1.5*Er[0] - 0.5*Er[1]
        Er_pl = self.staggered_fv.limited_extrapolation_Er(Er[0], Er[1])
        I, J   = self.quadrature.integrate_negative_angle(rho_pl)
        E_L    = 2.0*Er_pl*I
        F_L    = 0.0
        rho_L  = np.where(self.mu >= 0, 0.5*rho_pl[mirror]/I, 0.0)
        Edd_L  = self.quadrature.Eddington_Factor_Boundary(rho_L, rho_pl/(2.0*I))   # both halves normalised by E_L
        # ---- right, x = L: vacuum Marshak (incoming half = V_0/2), outgoing state from the last cell
        #      (extrapolating a steeply decaying tail changes sign; L is beyond the light cone)
        #rho_mr = 1.5*rho[:, -1] - 0.5*rho[:, -2]
        #Er_mr  = Er[-1]
        #Er_mr = self.staggered_fv.limited_extrapolation_Er(Er[-1], Er[-2])
        #K, Lm  = self.quadrature.integrate_positive_angle(rho_mr)
        #F_R    = 2.0*Er_mr*Lm - 0.5*self.V_0
        #E_R    = Er_mr*(K + 1.5*Lm) + 0.125*self.V_0
        #rho_R  = np.where(self.mu < 0, 0.5*(self.V_0 - 3.0*self.mu*F_R)/E_R, 0.0)
        #Edd_R = self.quadrature.Eddington_Factor_Boundary((Er_mr)*rho_mr/E_R,rho_R)
        # ---- right, x = L: reflecting, f_in(mu) = f_out(-mu) for mu < 0
        rho_mr = 1.5*rho[:, -1] - 0.5*rho[:, -2]
        Er_mr  = self.staggered_fv.limited_extrapolation_Er(Er[-1], Er[-2])
        K, Lm  = self.quadrature.integrate_positive_angle(rho_mr)
        E_R    = 2.0*Er_mr*K
        F_R    = 0.0
        rho_R  = np.where(self.mu < 0, 0.5*rho_mr[mirror]/K, 0.0)
        Edd_R  = self.quadrature.Eddington_Factor_Boundary(rho_mr/(2.0*K), rho_R)
        return self.make_BC(rho_L, rho_R, E_L, E_R, F_L, F_R, Edd_L, Edd_R)

    def Full_Iterative_Bacward_Euler(self, rho, Er, F, V, bc, dt):
        q_E, q_F, q_V = self.compute_source(Er, F, V, dt)
        assert np.all(Er > 0), "the conditional formulation requires E_r > 0 (start from a small positive E_r)"
        rho_old = rho
        Er_old  = Er
        V_old   = V
        bc_old  = bc
        it = 0
        res_0 = None
        while True:
            it += 1
            Edd_old = self.quadrature.Eddington_Factor(rho_old)        # used as computed (no clipping)
            self.Edd_range = (min(self.Edd_range[0], Edd_old.min()), max(self.Edd_range[1], Edd_old.max()))
            q_F = self.update_source_F(q_F, bc_old.F_L, bc_old.F_R)
            Er_new, F_new, V_new = self.Backward_Euler_moment_temperature(Edd_old, Er_old, V_old, q_E, q_F, q_V, dt)
            rho_new = self.Semi_Lagrangian_Implicit(rho, Edd_old, Er_new, F_new, V_new, V_old, dt, bc_old)
            rho_new = self.Invariance_Conservation(rho_new, rho)
            bc_new  = self.Compute_Su_Olson_BC(rho_new, Er_new)
            Indicator = self.Compute_Indicator(rho_new, Er_new, V_new, rho_old, Er_old, V_old)
            if it == 1:
                res_0 = Indicator
            elif Indicator < self.nonlinear_solver_tol*res_0 or Indicator < self.abs_tol:
                break
            rho_old = rho_new
            Er_old  = Er_new
            V_old   = V_new
            bc_old  = bc_new
        return rho_new, Er_new, F_new, V_new, bc_new