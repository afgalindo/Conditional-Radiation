import numpy as np
import pdb
from types import SimpleNamespace
from scipy import sparse
from scipy.optimize import fsolve
from scipy.optimize import newton
from scipy.sparse.linalg import spsolve
from scipy.interpolate import CubicSpline

class TimeIntegration_Implicit:
    def __init__(self, quadrature, mesh, staggered_fv, epsilon, Cv, T_incoming, T_initial,sigma):
        self.quadrature   = quadrature
        self.mu           = self.quadrature.mu
        self.N_mu         = quadrature.N_mu
        self.mesh         = mesh 
        self.Nz           = mesh.Nz
        self.N_faces      = mesh.N_faces
        self.idz          = self.mesh.idz
        self.z_cell_ext   = self.mesh.z_cell_ext
        self.dz           = self.mesh.dz
        self.staggered_fv = staggered_fv
        self.eps          = epsilon
        self.Cv           = Cv
        self.sigma        = sigma
        self.T_in         = T_incoming
        self.T_0          = T_initial
        self.D_E          = self.staggered_fv.D_faces/self.eps
        self.nonlinear_solver_tol = 1e-12
        self.abs_tol              = 1e-6 
    def make_BC(self, rho_L, rho_R, E_L, E_R, F_L, F_R, Edd_L, Edd_R):
            return SimpleNamespace(rho_L=rho_L, rho_R=rho_R, E_L=E_L, E_R=E_R,
                                F_L=F_L, F_R=F_R, Edd_L=Edd_L, Edd_R=Edd_R)
    def compute_dt(self,T,current_time, Time):
       sig_max = np.max(self.sigma(T))
       dt = self.dz**2
       if current_time + dt > Time:
           dt = Time - current_time
       return dt
    def L2_norm_angle_space(self,rho):
        quad_rho =[np.sum(rho[m,:]**2)*self.dz for m in range(self.N_mu)]
        return np.sqrt(self.quadrature.integrate_angle(quad_rho))
    def Compute_Indicator(self,rho_new,Er_new,T_new,rho_old,Er_old,T_old):
        res_rho   = self.L2_norm_angle_space(rho_new-rho_old)
        res_Er    = self.staggered_fv.L2_norm_center(Er_new-Er_old)
        res_T     = self.staggered_fv.L2_norm_center(T_new-T_old)
        return np.sqrt(res_rho**2+res_Er**2+res_T**2)
    def Invariance_Conservation(self, rho, rho_prev):
        dL        = rho-rho_prev           
        dL        = self.quadrature.Project_Residual(dL)
        rho       = rho_prev+dL
        return rho
    def construct_sparse_M_D(self, Edd, T, dt):
        idz            = np.arange(self.Nz)
        sigma_T        = self.sigma(T)
        idz_faces      = np.arange(self.N_faces)
        sigma_half     = np.zeros(self.N_faces)
        sigma_half[1:-1] = 2.0/(1/sigma_T[:-1]+1/sigma_T[1:])
        row_E  = idz
        col_E  = idz
        data_E = 1.0 / dt + sigma_T/ self.eps**2
        M_E = sparse.coo_matrix((data_E, (row_E, col_E)), shape=(self.Nz, self.Nz)).tocsr()
        row_T  = idz
        col_T  = idz
        data_T = sigma_T/self.eps**2
        M_T = sparse.coo_matrix((data_T, (row_T, col_T)), shape=(self.Nz, self.Nz)).tocsr()
        row_F  = range(self.N_faces)
        col_F  = range(self.N_faces)
        data_F = np.zeros(self.N_faces)
        data_F[0]    = 1.0
        data_F[-1]   = 1.0
        data_F[1:-1] = 1.0 / dt + sigma_half[1:-1]/self.eps**2
        M_F = sparse.coo_matrix((data_F, (row_F, col_F)), shape= (self.N_faces, self.N_faces)).tocsr()
        D_F      = self.staggered_fv.Construct_D_weight(Edd)/self.eps
        return M_E, M_F, M_T, D_F
    def construct_sparse_dB(self, T_old, dt):
        sigma_T  = self.sigma(T_old)
        row_dB  = range(self.Nz)
        col_dB  = range(self.Nz)
        data_dB = 4*sigma_T*T_old**3/self.eps**2
        dB = sparse.coo_matrix((data_dB, (row_dB, col_dB)), shape=(self.Nz, self.Nz)).tocsr()
        data_dB_P = self.Cv/dt+ data_dB 
        dB_P = sparse.coo_matrix((data_dB_P, (row_dB, col_dB)), shape=(self.Nz, self.Nz)).tocsr()
        return  dB, dB_P
    def compute_source(self, E, F, T,dt):
        q_E       = E/dt 
        q_F       = np.zeros(self.N_faces)
        q_F[0]    = F[0]
        q_F[-1]   = F[-1]
        q_F[1:-1] = F[1:-1]/dt
        q_T       = self.Cv*T/dt 
        return q_E, q_F, q_T
    def update_source_F(self, q_F,F_L,F_R):
        q_F[0]    = F_L
        q_F[-1]   = F_R
        return q_F
    def solve_T(self, M_T, E_new, T_old, q_T,dt):
        sigma_T = self.sigma(T_old)
        rhs     = M_T @ E_new + q_T
        equation = lambda T: self.Cv * T / dt + sigma_T * T**4 / self.eps**2 - rhs
        jacobian = lambda T: self.Cv / dt + 4 * sigma_T * T**3 / self.eps**2
        T_new = newton(equation, T_old, fprime=jacobian, tol=self.nonlinear_solver_tol)
        return T_new   
    def moment_temp_iteration(self, M_E, M_F, M_T, D_F,T_old, q_E, q_F, q_T,dt):
        dB, dB_P = self.construct_sparse_dB(T_old, dt)
        M_F_inv  = sparse.diags(1.0 / M_F.diagonal(),  format='csr')
        dB_P_inv = sparse.diags(1.0 / dB_P.diagonal(), format='csr')
        S   = M_E - self.D_E @ M_F_inv @ D_F - dB @ dB_P_inv @ M_T
        sigma_T   = self.sigma(T_old)
        rhs = (q_E+sigma_T*T_old**4/self.eps**2) - self.D_E @ M_F_inv @ q_F + dB @ dB_P_inv @ (q_T-(self.Cv*T_old/dt+sigma_T*T_old**4/self.eps**2))
        E_new = spsolve(S, rhs)
        F_new = M_F_inv @ (q_F - D_F @ E_new)
        T_new = self.solve_T(M_T, E_new, T_old, q_T, dt)
        return E_new, F_new, T_new
    def Backward_Euler_moment_temperature(self, Edd_old, Er, T, q_E, q_F, q_T, dt):
        Er_old = Er
        T_old  = T
        M_E, M_F, M_T, D_F = self.construct_sparse_M_D(Edd_old, T_old, dt)
        Er_new, F_new, T_new = self.moment_temp_iteration(M_E, M_F, M_T, D_F, T_old, q_E, q_F, q_T, dt)  
        Er_error = self.staggered_fv.L2_norm_center(Er_new - Er_old)
        T_error  = self.staggered_fv.L2_norm_center(T_new - T_old)
        res_0 = np.sqrt(Er_error**2 + T_error**2)  
        Er_old = Er_new
        T_old  = T_new
        while (True):
            M_E, M_F, M_T, D_F = self.construct_sparse_M_D(Edd_old, T_old, dt)
            Er_new, F_new, T_new = self.moment_temp_iteration(M_E, M_F, M_T, D_F, T_old, q_E, q_F, q_T, dt)
            Er_error = self.staggered_fv.L2_norm_center(Er_new - Er_old)
            T_error  = self.staggered_fv.L2_norm_center(T_new - T_old)
            Indicator = np.sqrt(Er_error**2 + T_error**2)  
            if Indicator < self.nonlinear_solver_tol * res_0 or Indicator < self.abs_tol:
                break
            Er_old = Er_new
            T_old  = T_new
        return Er_new, F_new, T_new
    def Semi_Lagrangian_Implicit(self, rho, Edd, Er, F, T, T_old ,dt, bc):
        rho_next = np.zeros_like(rho)
        rho_     = np.zeros_like(rho)
        L        = self.mesh.interval_length
        z_cell   = self.mesh.z_cell
        z_face   = self.mesh.z_face
        dErdz    = self.staggered_fv.grad_int_limited(Er, bc.E_L, bc.E_R)
        dEdd_Erdz= self.staggered_fv.grad_int(Edd*Er, bc.Edd_L*bc.E_L, bc.Edd_R*bc.E_R)
        dFdz     = self.staggered_fv.grad_face(F)          
        sig_     = self.sigma(T_old)
        dErdz_   = np.interp(z_cell, z_face,dErdz)
        dEdd_Erdz_ = np.interp(z_cell, z_face,dEdd_Erdz)
        Er_tim_eps= self.eps*Er
        for m in range(self.N_mu):
            velocity = self.mu[m] / self.eps 
            z_departure = (z_cell- velocity * dt)
            if self.mu[m] >= 0:
                rho_extended = np.concatenate(([bc.rho_L[m]], rho[m, :]))
                ind_bc          = z_departure < self.mesh.left_boundary
                ind_int         = z_departure >= self.mesh.left_boundary
                rho_[m,ind_bc]  = bc.rho_L[m]
                rho_[m,ind_int] = np.interp(z_departure[ind_int], self.mesh.z_left_ext, rho_extended)
            else:
                rho_extended    = np.concatenate((rho[m, :],[bc.rho_R[m]]))
                ind_bc          = z_departure > self.mesh.right_boundary
                ind_int         = z_departure <= self.mesh.right_boundary
                rho_[m,ind_bc]  = bc.rho_R[m]
                rho_[m,ind_int] = np.interp(z_departure[ind_int], self.mesh.z_right_ext, rho_extended)
            Sigma_1 = ((dFdz-self.mu[m]*dErdz_)-sig_*T**4/self.eps)/Er_tim_eps
            Sigma_2 = (0.5*sig_*T**4/self.eps+1.5*self.mu[m]*(dEdd_Erdz_-self.mu[m]*dFdz))/Er_tim_eps
            rho_next[m,:]= (rho_[m, :]+dt*Sigma_2)/(1.0-dt*Sigma_1)
        return rho_next
    def Compute_MW_BC(self, rho):
            rho_pl = 1.5*rho[:,0]  - 0.5*rho[:,1]
            rho_mr = 1.5*rho[:,-1] - 0.5*rho[:,-2]
            I, J = self.quadrature.integrate_negative_angle(rho_pl)
            K, L = self.quadrature.integrate_positive_angle(rho_mr)
            denl  = 1.0-I+1.5*J
            E_pl = (0.5*self.T_in**4)*(I-1.5*J-0.75)/denl
            E_ml = 0.5*self.T_in**4
            E_L = E_pl+E_ml
            F_pl = (self.T_in**4)*(-0.25*I+0.625*J+0.25)/denl
            F_ml = 0.25*self.T_in**4
            F_L= F_pl+F_ml
            denr = 1-K-1.5*L
            E_mr = (0.5*self.T_0**4)*(K+1.5*L-0.75)/denr
            E_pr = 0.5*self.T_0**4
            E_R = E_mr+E_pr
            F_mr = (self.T_0**4)*(0.25*K+0.625*L-0.25)/denr
            F_pr = -0.25*self.T_0**4
            F_R = F_mr+F_pr
            rho_L = np.zeros(self.N_mu)
            rho_R = np.zeros(self.N_mu)
            for m in range(self.N_mu):
                if self.mu[m] >= 0:
                    rho_L[m] = 0.5*(self.T_in**4-3*self.mu[m]*F_L)/E_L
                else:
                    rho_R[m] = 0.5*(self.T_0**4-3*self.mu[m]*F_R)/E_R
            Edd_L  = self.quadrature.Eddington_Factor_Boundary(rho_L,rho_pl)
            Edd_R = self.quadrature.Eddington_Factor_Boundary(rho_mr,rho_R)
            bc_new = self.make_BC(rho_L,rho_R,E_L,E_R,F_L,F_R,Edd_L,Edd_R)
            return bc_new
    def Compute_MW_BC_Alternative(self, rho, Er):
        rho_pl = 1.5*rho[:,0]  - 0.5*rho[:,1]
        rho_mr = 1.5*rho[:,-1] - 0.5*rho[:,-2]
        I, J = self.quadrature.integrate_negative_angle(rho_pl)
        K, L = self.quadrature.integrate_positive_angle(rho_mr)
        Er_pl = 1.5*Er[0]  - 0.5*Er[1]
        Er_mr = 1.5*Er[-1] - 0.5*Er[-2]
        F_L = 2.0*Er_pl*J + 0.5*self.T_in**4
        E_L = Er_pl*(I - 1.5*J) + 0.125*self.T_in**4
        F_R = 2.0*Er_mr*L - 0.5*self.T_0**4
        E_R = Er_mr*(K + 1.5*L) + 0.125*self.T_0**4
        rho_L = np.zeros(self.N_mu)
        rho_R = np.zeros(self.N_mu)
        for m in range(self.N_mu):
            if self.mu[m] >= 0:
                rho_L[m] = 0.5*(self.T_in**4-3*self.mu[m]*F_L)/E_L
            else:
                rho_R[m] = 0.5*(self.T_0**4-3*self.mu[m]*F_R)/E_R
        Edd_L  = self.quadrature.Eddington_Factor_Boundary(rho_L,rho_pl)
        Edd_R = self.quadrature.Eddington_Factor_Boundary(rho_mr,rho_R)
        bc_new = self.make_BC(rho_L,rho_R,E_L,E_R,F_L,F_R,Edd_L,Edd_R)
        return bc_new
    def Full_Iterative_Bacward_Euler(self, rho, Er, F, T, bc, dt):
        q_E, q_F, q_T = self.compute_source(Er, F, T, dt)
        rho_old = rho
        Er_old  = Er
        F_old   = F
        T_old   = T
        bc_old  = bc
        it = 0
        res_0 = None
        while True:
            it += 1
            Edd_old = self.quadrature.Eddington_Factor(rho_old)
            q_F = self.update_source_F(q_F, bc_old.F_L, bc_old.F_R)
            Er_new, F_new, T_new = self.Backward_Euler_moment_temperature(Edd_old, Er_old, T_old, q_E, q_F, q_T, dt)
            rho_new = self.Semi_Lagrangian_Implicit(rho, Edd_old, Er_new, F_new, T_new, T_old, dt,bc_old)
            rho_new = self.Invariance_Conservation(rho_new, rho)
            #bc_new   = self.Compute_MW_BC(rho_new)
            bc_new  = self.Compute_MW_BC_Alternative(rho_new, Er_new)
            Indicator = self.Compute_Indicator(rho_new, Er_new, T_new, rho_old, Er_old, T_old)
            if it == 1:
                res_0 = Indicator
            elif Indicator < self.nonlinear_solver_tol * res_0 or Indicator < self.abs_tol:
                break
            rho_old = rho_new
            Er_old  = Er_new
            F_old   = F_new
            T_old   = T_new
            bc_old  = bc_new
        rho_next = rho_new
        Er_next  = Er_new
        F_next   = F_new
        T_next   = T_new
        bc_next  = bc_new
        return rho_next, Er_next, F_next, T_next, bc_next
    def Full_Iterative_Midpoint(self, rho, Er, F, T, bc, dt):
        dt_half = 0.5*dt
        rho_new, Er_new, F_new, T_new, bc_new = self.Full_Iterative_Bacward_Euler(rho,Er,F,T,bc,dt_half)
        Er_next        = 2.0*Er_new - Er
        F_next         = 2.0*F_new -  F
        T_next         = 2.0*T_new - T
        rho_next       = 2.0*rho_new - rho
        bc_next        = self.make_BC(2.0*bc_new.rho_L-bc.rho_L,
                                      2.0*bc_new.rho_R-bc.rho_R,
                                      2.0*bc_new.E_L-bc.E_L,
                                      2.0*bc_new.E_R-bc.E_R,
                                      2.0*bc_new.F_L-bc.F_L,
                                      2.0*bc_new.F_R-bc.F_R,
                                      2.0*bc_new.Edd_L-bc.Edd_L,
                                      2.0*bc_new.Edd_R-bc.Edd_R)
        return rho_next, Er_next, F_next, T_next, bc_next
