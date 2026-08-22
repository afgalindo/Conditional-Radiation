import numpy as np
from scipy import sparse
from scipy.optimize import fsolve
from scipy.optimize import newton
from scipy.sparse.linalg import spsolve
from scipy.interpolate import CubicSpline
#import pyamg
#For now we are going to implement a fully implicit scheme (Backward Euler) for 
#the moment-temperature system, given lagged Eddington factor Edd and the Temperaturature.

class TimeIntegration_Implicit:
    def __init__(self, quadrature, mesh, staggered_fv, epsilon, Cv, T_incoming, T_initial,sigma):
        self.quadrature   = quadrature
        self.mu           = self.quadrature.mu
        self.N_mu         = quadrature.N_mu
        self.mesh         = mesh 
        self.Nz           = mesh.Nz
        self.N_faces      = mesh.N_faces
        self.idz          = self.mesh.idz   #Used to handle BC in SL setting
        self.z_cell_ext   = self.mesh.z_cell_ext #Used to handle BC in SL setting
        self.dz           = self.mesh.dz
        self.staggered_fv = staggered_fv
        self.eps          = epsilon
        self.Cv           = Cv
        self.sigma        = sigma #Cross-section
        self.T_in         = T_incoming # Incoming temperature for boundary conditions
        self.T_0          = T_initial  # Just pass it as a constant.
        # Matrices required for Backward Euler Implicit Time Integration
        self.D_E          = self.staggered_fv.D_faces/self.eps  # Derivative matrix for the energy equation.  
        # Tolerance for nonlinear solvers
        self.nonlinear_solver_tol = 1e-12
        self.abs_tol              = 1e-6 # To unstuck the solver.
    def compute_dt(self,T,current_time, Time):
       # Warning: with the 1/eps^2 scaling in your residuals, 
       # you may need an even smaller CFL (e.g., cfl * eps**2)  
       #sig_min = np.max(self.sigma(T))
       dt = 0.1*self.dz**2
       if current_time + dt > Time:
           dt = Time - current_time
       return dt
    
    def L2_norm_angle_space(self,rho):
        quad_rho =[np.sum(rho[m,:]**2)*self.dz for m in range(self.N_mu)]
        return np.sqrt(self.quadrature.integrate_angle(quad_rho))
    # Computes the indicator for convergence criteria exterior loop.
    def Compute_Indicator(self,rho_new,Er_new,T_new,rho_old,Er_old,T_old):
        res_rho   = self.L2_norm_angle_space(rho_new-rho_old)
        res_Er    = self.staggered_fv.L2_norm_center(Er_new-Er_old)
        res_T     = self.staggered_fv.L2_norm_center(T_new-T_old)
        return np.sqrt(res_rho**2+res_Er**2+res_T**2)
    # Computes the Boundary conditions for the Marshak wave problem. 
    # This is used throughout the time integration process.
    
    def Compute_MW_BC(self, rho):
        """
        This function computes the boundary conditions for the Marshak wave problem.
        It will use the values of the conditional distribution from the previous iteration.
        These are computed of course 

        rho: Are the conditional distribution values.
        """

        # First we perform a zero order extrapolation for the interior values
        # at the boundaries.
        # An higher order extrapolation can be done too.
        rho_pl = rho[:,0]  # Interior left values at the boundary.
        rho_mr = rho[:,-1] # Interior right values at the boundary.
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
        # Compute the new values of the conditional distribution at the boundaries.
        rho_L = np.zeros(self.N_mu)
        rho_R = np.zeros(self.N_mu)
        for m in range(self.N_mu):
            if self.mu[m] >= 0:
                rho_L[m] = 0.5*(self.T_in**4-3*self.mu[m]*F_L)/E_L
            else:
                rho_R[m] = 0.5*(self.T_0**4-3*self.mu[m]*F_R)/E_R

        Edd_L  = self.quadrature.Eddington_Factor_Boundary(rho_L,rho_pl)
        Edd_R = self.quadrature.Eddington_Factor_Boundary(rho_mr,rho_R)
        return rho_L, rho_R, E_L, E_R, F_L, F_R, Edd_L, Edd_R 
    # Enforces the invariant conservation modifying the residual 
    # of the previous time step.
    def Invariance_Conservation(self, rho, rho_prev):
        # CONSERVATION OF INVARIANTS STEP HERE
        dL        = rho-rho_prev           
        dL        = self.quadrature.Project_Residual(dL)
        rho       = rho_prev+dL
        return rho

    def construct_sparse_M_D(self, Edd, T, dt):
        """
        Construct the sparse block matrices:
        M_E: Mass matrix for the energy equation.
        M_F: Mass matrix for the flux equation.
        M_T: Mass matrix for the temperature equation.
        D_F: Derivative matrix for the flux equation.

        For now they will depend on the lagged Eddington factor and temperature, 
        but they could be constructed using the current time step values in a nonlinear solver.
        """
        idz            = np.arange(self.Nz)
        #=====================================
        # Compute opacity
        #=====================================
        sigma_T        = self.sigma(T)
        idz_faces      = np.arange(self.N_faces)
        # Dirichlert boundary condition assumed below.
        sigma_half     = np.zeros(self.N_faces)
        sigma_half[1:-1] = 2.0/(1/sigma_T[:-1]+1/sigma_T[1:]) # Harmonic average for the interior faces.
        #sigma_half      = 2.0/(1/sigma_T[idz_faces % self.Nz]+1/sigma_T[(idz_faces-1)%self.Nz]) # Harmonic average fancier.
        #====================================
        " Construct M_E"
        #=====================================
        # M_E: Mass matrix for the energy equation
        # Interior block: diagonal entries (1/dt + sigma/eps^2)
        #=====================================
        row_E  = idz
        col_E  = idz
        data_E = 1.0 / dt + sigma_T/ self.eps**2

        M_E = sparse.coo_matrix((data_E, (row_E, col_E)), shape=(self.Nz, self.Nz)).tocsr()
        " Construct M_T"
        row_T  = idz
        col_T  = idz
        data_T = sigma_T/self.eps**2
        # No need to enforce BC.
        M_T = sparse.coo_matrix((data_T, (row_T, col_T)), shape=(self.Nz, self.Nz)).tocsr()

        " Construct M_F"
  
        row_F  = range(self.N_faces)
        col_F  = range(self.N_faces)
        data_F = np.zeros(self.N_faces)
        data_F[0]    = 1.0
        data_F[-1]   = 1.0
        data_F[1:-1] = 1.0 / dt + sigma_half[1:-1]/self.eps**2
        M_F = sparse.coo_matrix((data_F, (row_F, col_F)), shape= (self.N_faces, self.N_faces)).tocsr()

        #================================
        # Construct the sparse derivative matrix D_F for the flux equation.
        #================================
        " Construct D_F"
        D_F      = self.staggered_fv.Construct_D_weight(Edd)/self.eps
        return M_E, M_F, M_T, D_F
    
    def construct_sparse_dB(self, T_old, dt):
        """
        dB: Matrix for the linearized temperature terms in the energy equation.
        dB_P: Matrix for the linearized temperature terms in the flux equation.

        """
        sigma_T  = self.sigma(T_old)
        
        " Construct dB"
        row_dB  = range(self.Nz)
        col_dB  = range(self.Nz)
        data_dB = 4*sigma_T*T_old**3/self.eps**2
        dB = sparse.coo_matrix((data_dB, (row_dB, col_dB)), shape=(self.Nz, self.Nz)).tocsr()
        "Construct dB_P"
        data_dB_P = self.Cv/dt+ data_dB 
        dB_P = sparse.coo_matrix((data_dB_P, (row_dB, col_dB)), shape=(self.Nz, self.Nz)).tocsr()
        return  dB, dB_P
    #==================================================
    #= Computes the source term for the moment-temperature system. =
    #==================================================
    # Source terms for E and T. Since this will be constant during the iteration process, we can compute it once and pass it to the iterative solver.
    def compute_source(self, E, F, T,dt):
        # Compute the source term for the energy equation       
        q_E       = E/dt 
        q_F       = np.zeros(self.N_faces) # This will be updated at each iteration since it depends on the implicit BC.
       #Initial Guess of course is gonna be given by the previous time step.
        q_F[0]    = F[0]
        q_F[-1]   = F[-1]
        q_F[1:-1] = F[1:-1]/dt
        q_T       = self.Cv*T/dt 
        return q_E, q_F, q_T
    # Source for F. This source needs to be computed at each iteration since it depends on the implicit BC.
    def update_source_F(self, q_F,F_L,F_R):
        q_F[0]    = F_L
        q_F[-1]   = F_R
        return q_F
    # ==================================================
    def solve_T(self, M_T, E_new, T_old, q_T,dt):
        sigma_T = self.sigma(T_old)
        rhs     = M_T @ E_new + q_T

        equation = lambda T: self.Cv * T / dt + sigma_T * T**4 / self.eps**2 - rhs
        jacobian = lambda T: self.Cv / dt + 4 * sigma_T * T**3 / self.eps**2

        T_new = newton(equation, T_old, fprime=jacobian, tol=self.nonlinear_solver_tol)
        return T_new   
    # The sources have to be given. 
    def moment_temp_iteration(self, M_E, M_F, M_T, D_F,T_old, q_E, q_F, q_T,dt):
        dB, dB_P = self.construct_sparse_dB(T_old, dt)
        # Invert diagonals onces
        M_F_inv  = sparse.diags(1.0 / M_F.diagonal(),  format='csr')
        dB_P_inv = sparse.diags(1.0 / dB_P.diagonal(), format='csr')
        
        S   = M_E - self.D_E @ M_F_inv @ D_F - dB @ dB_P_inv @ M_T   # This is the Schur complement.
        sigma_T   = self.sigma(T_old)
        rhs = (q_E+sigma_T*T_old**4/self.eps**2) - self.D_E @ M_F_inv @ q_F - dB @ dB_P_inv @ (q_T-(self.Cv*T_old/dt+sigma_T*T_old**4/self.eps**2))   # RHS aof the Schur complement.
    
        E_new = spsolve(S, rhs)
        F_new = M_F_inv @ (q_F - D_F @ E_new)
        T_new = self.solve_T(M_T, E_new, T_old, q_T, dt)
        return E_new, F_new, T_new
    
    def Backward_Euler_moment_temperature(self, Edd_old, Er, T, q_E, q_F, q_T, dt):
        Er_old = Er
        T_old  = T
        #=========================================================================
        # Perform one iteration to compute the reference.
        #=========================================================================
        M_E, M_F, M_T, D_F = self.construct_sparse_M_D(Edd_old, T_old, dt)
        Er_new, F_new, T_new = self.moment_temp_iteration(M_E, M_F, M_T, D_F, T_old, q_E, q_F, q_T, dt)  
        # Check for convergence 
        Er_error = self.staggered_fv.L2_norm_center(Er_new - Er_old)
        T_error  = self.staggered_fv.L2_norm_center(T_new - T_old)
        res_0 = np.sqrt(Er_error**2 + T_error**2)  
        #('residual', res_0)
        #============================================================================
        Er_old = Er_new
        T_old  = T_new
        # Update 
        while (True):
            M_E, M_F, M_T, D_F = self.construct_sparse_M_D(Edd_old, T_old, dt)
            Er_new, F_new, T_new = self.moment_temp_iteration(M_E, M_F, M_T, D_F, T_old, q_E, q_F, q_T, dt)
            
            # Check for convergence 
            Er_error = self.staggered_fv.L2_norm_center(Er_new - Er_old)
            T_error  = self.staggered_fv.L2_norm_center(T_new - T_old)
            Indicator = np.sqrt(Er_error**2 + T_error**2)  
            if Indicator < self.nonlinear_solver_tol * res_0 or Indicator < self.abs_tol:
                break
         
            Er_old = Er_new
            T_old  = T_new

        return Er_new, F_new, T_new


    # Implicit solve SL method
    # sig_ lag is the lagged oppacity at time $n$ # Put it back again later.
    def Semi_Lagrangian_Implicit(self, rho, Edd, Er, F, T, T_old ,dt, rho_L, rho_R, E_L, E_R, Edd_L, Edd_R):
        """
        Solves rho_t + mu*rho_z = Source. Implicitly.
        Note: This is for periodic BC.
        rho: matrix of shape (N_mu, N_z)
        """
        rho_next = np.zeros_like(rho)
        rho_     = np.zeros_like(rho) # The values of rho at the departure point.
        L                 = self.mesh.interval_length
        # We want to update the interior cells
        z_cell            = self.mesh.z_cell
        z_face            = self.mesh.z_face
        # Computing quantities to compute the Source term.
        dErdz             = self.staggered_fv.grad_int(Er, E_L, E_R)
        dEdd_Erdz         = self.staggered_fv.grad_int(Edd*Er, Edd_L*E_L, Edd_R*E_R)
        dFdz              = self.staggered_fv.grad_face(F)          
        sig_       = self.sigma(T_old)
        dErdz_     = np.interp(z_cell, z_face,dErdz)
        dEdd_Erdz_ = np.interp(z_cell, z_face,dEdd_Erdz)
        # Useful value here
        Er_tim_eps= self.eps*Er
        for m in range(self.N_mu):
            velocity = self.mu[m] / self.eps 
            z_departure = (z_cell- velocity * dt)  # This assumes that the left point is zero.
            # Sweep positive values first
            if self.mu[m] >= 0:
                # Velocity is mu[m] / epsilon (if you are solving the epsilon-scaled eqn)
                rho_extended = np.concatenate(([rho_L[m]], rho[m, :]))
                ind_bc          = z_departure < self.mesh.left_boundary # Indeces where the departure point is outside the domain.
                ind_int         = z_departure >= self.mesh.left_boundary # Indeces where the departure point is inside the domain.
                rho_[m,ind_bc]  = rho_L[m]  # Enforce left boundary condition
                rho_[m,ind_int] = np.interp(z_departure[ind_int], self.mesh.z_left_ext, rho_extended)  # Use regular 1d interpolation   
            else:
                rho_extended    = np.concatenate((rho[m, :],[rho_R[m]]))
                ind_bc          = z_departure > self.mesh.right_boundary # Indeces where the departure point is outside the domain.
                ind_int         = z_departure <= self.mesh.right_boundary # Indeces where the departure point is inside the domain.
                rho_[m,ind_bc]  = rho_R[m]  # Enforce right boundary condition
                rho_[m,ind_int] = np.interp(z_departure[ind_int], self.mesh.z_right_ext, rho_extended)  # Use regular 1d interpolation

            
            Sigma_1 = ((dFdz-self.mu[m]*dErdz_)-sig_*T**4/self.eps)/Er_tim_eps
            Sigma_2 = (0.5*sig_*T**4/self.eps+1.5*self.mu[m]*(dEdd_Erdz_-self.mu[m]*dFdz))/Er_tim_eps
            
            rho_next[m,:]= (rho_[m, :]+dt*Sigma_2)/(1.0-dt*Sigma_1)
       
        return rho_next

    
    def Full_Iterative_Bacward_Euler(self,rho,Er,F,T,dt):

        """
        Fully iterative Bacward Euler time evolution.
        """
        # rho will stay the same during the iteration process.
        # Compute sources for the moment-temperature system
        # which will stay the same through the whole iterative process.
        q_E, q_F, q_T = self.compute_source(Er, F, T, dt)

        # Iteration initialization.

        rho_old = rho
        Er_old  = Er
        T_old   = T
        #============================================================================================================================
        Edd_old  = self.quadrature.Eddington_Factor(rho_old)
        #=============================
        # Compute boundary conditions.  # Need to define this function!
        rho_L, rho_R, E_L, E_R, F_L, F_R, Edd_L, Edd_R = self.Compute_MW_BC(rho_old)
        # print('E_L=',E_L)
        # print('E_R=',E_R)
        # print('F_L=',F_L)
        # print('F_R=',F_R)
        # print('E_L=',E_L)
        # print('E_R=',E_R)
        # print('Edd_L=',Edd_L)
        # print('Edd_R=',Edd_R)
        # print('rho_L=',rho_L)
        # print('rho_R=',rho_R)
        # Edd=self.quadrature.Eddington_Factor(rho_old)
        # print('Edd=',Edd)

        # Returns, rho^-_L, rho^+_R, E_L, E_R, F_L, F_R, Edd_L, Edd_R.
        # Enforce BC inq_F here.
        q_F = self.update_source_F(q_F, F_L, F_R)
        # Perform one iteration to store residual.
        Er_new, F_new, T_new = self.Backward_Euler_moment_temperature(Edd_old, Er_old, T_old,q_E, q_F, q_T,dt) # I think this stays the same.
        # Include in the function below 
        # rho^-_L, rho^+_R, E_L, E_R, F_L, F_R, Edd_L, Edd_R. Add New parameters!
        rho_new   = self.Semi_Lagrangian_Implicit(rho, Edd_old, Er_new, F_new, T_new ,T_old,dt, rho_L, rho_R, E_L, E_R, Edd_L, Edd_R )
        # Invariant preservation routines here
        rho_new = self.Invariance_Conservation(rho_new,rho)
        res_0   = self.Compute_Indicator(rho_new,Er_new,T_new,rho_old,Er_old,T_old)
        #print("res",res_0)
        #============================================================================================================================
        # Update values of the iteration.
        #============================================================================================================================
        rho_old   = rho_new
        Er_old    = Er_new
        T_old     = T_new
        #============================================================================================================================
        while(True):
            # Update q_F using F_L and F_R.
            Edd_old  = self.quadrature.Eddington_Factor(rho_old)
            # Compute boundary conditions. 
            rho_L, rho_R, E_L, E_R, F_L, F_R, Edd_L, Edd_R = self.Compute_MW_BC(rho_old)
            # Enforce boundary conditions on the source of F
            q_F=self.update_source_F(q_F,F_L,F_R)
            # Evolve moments.
            Er_new, F_new, T_new = self.Backward_Euler_moment_temperature(Edd_old, Er_old, T_old,q_E, q_F, q_T,dt)
            # Include in the function below 
            # rho^-_L, rho^+_R, E_L, E_R, F_L, F_R, Edd_L, Edd_R. Probably 
            rho_new   = self.Semi_Lagrangian_Implicit(rho, Edd_old, Er_new, F_new, T_new ,T_old,dt, rho_L, rho_R, E_L, E_R, Edd_L, Edd_R )
            # Invariant preservation routines here
            rho_new = self.Invariance_Conservation(rho_new,rho)
            # Computes indicator to check convergence.
            Indicator=self.Compute_Indicator(rho_new,Er_new,T_new,rho_old,Er_old,T_old)
            if Indicator < self.nonlinear_solver_tol*res_0 or Indicator < self.abs_tol:
                break
            # Update the values of the iteration
            rho_old   = rho_new
            Er_old    = Er_new
            T_old     = T_new
        
        rho_next = rho_new
        Er_next  = Er_new
        F_next   = F_new
        T_next   = T_new
        return rho_next, Er_next, F_next, T_next
   