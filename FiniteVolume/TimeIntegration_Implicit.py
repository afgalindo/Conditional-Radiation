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
    def __init__(self, quadrature, mesh, staggered_fv, epsilon, Cv, T_incoming, sigma):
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
        # Matrices required for Backward Euler Implicit Time Integration
        self.D_E          = self.staggered_fv.D_faces/self.eps  # Derivative matrix for the energy equation.  
        # Tolerance for nonlinear solvers
        self.nonlinear_solver_tol = 1e-6
    def compute_dt(self, current_time, Time):
       # Warning: with the 1/eps^2 scaling in your residuals, 
       # you may need an even smaller CFL (e.g., cfl * eps**2)  
       dt = 0.1*self.dz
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

    # Enforces the invariant conservation modifying the residual 
    # of the previous time step.
    def Invariance_Conservation(self, rho, rho_prev):
        # CONSERVATION OF INVARIANTS STEP HERE
        dL        = rho-rho_prev           
        dL        = self.quadrature.Project_Residual(dL)
        rho       = rho_prev+dL
        return rho

    def Semi_Lagrangian_Evol(self, rho, Edd, Er, F, T ,dt):
        """
        Solves rho_t + mu*rho_z = Source
        rho: matrix of shape (N_mu, N_cells + 2*Ng)
        """
        rho_next = np.zeros_like(rho)
        # We want to update the interior cells
        z_cell            = self.mesh.z_cell
        z_face            = self.mesh.z_face
        L                 = self.mesh.interval_length
        dErdz             = self.staggered_fv.grad_int(Er)
        dEdd_Erdz         = self.staggered_fv.grad_int(Edd*Er)
        dFdz              = self.staggered_fv.grad_face(F)  
        # Extended quantities periodically
        
        for m in range(self.N_mu):
            # Velocity is mu[m] / epsilon (if you are solving the epsilon-scaled eqn)
            velocity = self.mu[m] / self.eps 
            z_departure = (z_cell- velocity * dt) % L # This assumes that the left point is zero.
            # 3. Interpolate from the old rho at z_star
            # We use the full z_cell and the row rho[m,:] to interpolate
            rho_next[m,:] = np.interp(z_departure, self.z_cell_ext, np.take(rho[m,:],self.idz,mode= "wrap")) # Periodic Extension
            Er_           = np.interp(z_departure, self.z_cell_ext, np.take(Er,self.idz,mode="wrap"))        # Periodic Extension
            T_            = np.interp(z_departure, self.z_cell_ext, np.take(T,self.idz,mode="wrap"))         # Periodic Extension
            sig_       = self.sigma(T_)
            dErdz_     = np.interp(z_departure, z_face,dErdz)
            dEdd_Erdz_ = np.interp(z_departure, z_face,dEdd_Erdz)
            dF_dz_     = np.interp(z_departure, self.z_cell_ext, np.take(dFdz,self.idz,mode="wrap"))

            source     = sig_*T_**4*(0.5-rho_next[m,:])/self.eps
            source     += rho_next[m,:]*(dF_dz_-self.mu[m]*dErdz_)
            source     += 1.5*self.mu[m]*(dEdd_Erdz_-self.mu[m]*dF_dz_)   
            source     /= (self.eps*Er_)

            rho_next[m,:] += dt*source

        # Invariants conservation step
        rho_next = self.Invariance_Conservation(rho_next,rho)
        return rho_next
    
        #==================================================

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
        # Periodic boundary condition assumed below.
        sigma_half     = 0.5*(sigma_T[idz_faces % self.Nz]+sigma_T[(idz_faces-1)%self.Nz]) #Normal average here.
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
        data_F = 1.0 / dt + sigma_half/self.eps**2
        M_F = sparse.coo_matrix((data_F, (row_F, col_F)), shape= (self.N_faces, self.N_faces)).tocsr()

        #================================
        # Construct the sparse derivative matrix D_F for the flux equation.
        #================================
        " Construct D_F"
        D_F      = self.staggered_fv.Construct_D_weight(Edd)
        return M_E, M_F, M_T, D_F
    
    def construct_sparse_dB(self, T_prev, T_0, dt):
        """
        dB: Matrix for the linearized temperature terms in the energy equation.
        dB_P: Matrix for the linearized temperature terms in the flux equation.

        """
        sigma_T  = self.sigma(T_prev)
        
        " Construct dB"
        row_dB  = range(self.Nz)
        col_dB  = range(self.Nz)
        data_dB = 4*sigma_T*T_0**3/self.eps**2
        dB = sparse.coo_matrix((data_dB, (row_dB, col_dB)), shape=(self.Nz, self.Nz)).tocsr()
        "Construct dB_P"
        data_dB_P = self.Cv/dt+ data_dB 
        dB_P = sparse.coo_matrix((data_dB_P, (row_dB, col_dB)), shape=(self.Nz, self.Nz)).tocsr()
        return  dB, dB_P
    
    def compute_source(self, E, F, T,dt):
        # Compute the source term for the energy equation       
        q_E = E/dt 
        q_F = F/dt
        q_T = self.Cv*T/dt 
        return q_E, q_F, q_T

    def solve_T(self, M_T, E_next, T_prev, T_0, dt):
        sigma_T = self.sigma(T_prev)
        rhs     = M_T @ E_next + self.Cv * T_prev / dt

        equation = lambda T: self.Cv * T / dt + sigma_T * T**4 / self.eps**2 - rhs
        jacobian = lambda T: self.Cv / dt + 4 * sigma_T * T**3 / self.eps**2

        T_next = newton(equation, T_0, fprime=jacobian, tol=self.nonlinear_solver_tol)
        return T_next    
    # The sources have to be given. 
    def moment_temp_iteration(self, M_E, M_F, M_T, D_F, T_0,E_prev, F_prev, T_prev, q_E, q_F, q_T,dt):
        dB, dB_P = self.construct_sparse_dB(T_prev, T_0, dt)
        # Invert diagonals once
        M_F_inv  = sparse.diags(1.0 / M_F.diagonal(),  format='csr')
        dB_P_inv = sparse.diags(1.0 / dB_P.diagonal(), format='csr')
    
        #q_E, q_F, q_T = self.compute_source(E_prev, F_prev, T_prev, dt) #Computes the source term.
    
        S   = M_E - self.D_E @ M_F_inv @ D_F - dB @ dB_P_inv @ M_T   # This is the Schur complement.
        sigma_T   = self.sigma(T_prev)
        rhs = (q_E+sigma_T*T_0**4/self.eps**2) - self.D_E @ M_F_inv @ q_F - dB @ dB_P_inv @ (q_T-(self.Cv*T_0/dt+sigma_T*T_0**4/self.eps**2))   # RHS of the Schur complement.
    
        E_next = spsolve(S, rhs)
        F_next = M_F_inv @ (q_F - D_F @ E_next)
        T_next = self.solve_T(M_T, E_next, T_prev,T_0, dt)
        return E_next, F_next, T_next

    def Backward_Euler_moment_temperature(self, Edd_prev, E_prev, F_prev, T_prev, q_E, q_F, q_T,dt):
        """
        Evolve the moment-temperature system using a
        fully implict scheme (Backward Euler) for one time step.
        
        @Parameters: 
        Edd_prev: Lagged Eddington factor at the previous time step.
        T_prev: Temperature at the previous time step.
        E_prev: Energy at the previous time step.
        F_prev: Flux at the previous time step.
        dt: Time step size.
        """
        # For the first iteration, we can use the previous time step values as the initial guess.

        E_0 = E_prev
        T_0 = T_prev
        # Construt the sparse matrices M_E, M_F, M_T, D_F based on the lagged Eddington factor and temperature.
        M_E, M_F, M_T, D_F = self.construct_sparse_M_D(Edd_prev, T_prev, dt)
        # Perform one iteration to compute the res_0
        # Perform the nonlinear iteration to solve for E_next, F_next, and T_next.
        #======================================================================================
        E_new, F_new, T_new = self.moment_temp_iteration(M_E, M_F, M_T, D_F, T_0 , E_prev,F_prev, T_prev,q_E, q_F, q_T, dt)
        # Check for convergence using the L2 norm of the difference between successive iterates.
        E_error   = self.staggered_fv.L2_norm_center(E_new - E_0)
        T_error   = self.staggered_fv.L2_norm_center(T_new - T_0)

        res_0 = np.sqrt(E_error**2 + T_error**2)  
         #print(f"Nonlinear iteration indicator: {Indicator:.2e}")

        while (True):
            E_new, F_new, T_new = self.moment_temp_iteration(M_E, M_F, M_T, D_F, T_0 , E_prev,F_prev, T_prev,q_E, q_F, q_T, dt)
            # Check for convergence using the L2 norm of the difference between successive iterates.
            E_error   = self.staggered_fv.L2_norm_center(E_new - E_0)
            T_error   = self.staggered_fv.L2_norm_center(T_new - T_0)

            Indicator = np.sqrt(E_error**2 + T_error**2)  
            #print(f"Nonlinear iteration indicator: {Indicator:.2e}")

            if Indicator < self.nonlinear_solver_tol*res_0:
                break

            # Update the previous iterates for the next iteration.
            E_0 = E_new
            T_0 = T_new

        E_next = E_new
        F_next = F_new
        T_next = T_new

        return E_next, F_next, T_next

        # Implicit solve SL method
    # sig_ lag is the lagged oppacity at time $n$ # Put it back again later.
    def Semi_Lagrangian_Implicit(self, rho, Edd, Er, F, T ,dt):
        """
        Solves rho_t + mu*rho_z = Source. Implicitly.
        Note: This is for periodic BC.
        rho: matrix of shape (N_mu, N_cells + 2*Ng)
        """
        rho_next = np.zeros_like(rho)
        rho_     = np.zeros_like(rho) # The values of rho at the departure point.
        L                 = self.mesh.interval_length
        # We want to update the interior cells
        z_cell            = self.mesh.z_cell
        z_face            = self.mesh.z_face
        # Computing quantities to compute the Source term.
        dErdz             = self.staggered_fv.grad_int(Er)
        dEdd_Erdz         = self.staggered_fv.grad_int(Edd*Er)
        dFdz              = self.staggered_fv.grad_face(F)          
        sig_       = self.sigma(T)
        dErdz_     = np.interp(z_cell, z_face,dErdz)
        dEdd_Erdz_ = np.interp(z_cell, z_face,dEdd_Erdz)
        # Useful value here
        Er_tim_eps= self.eps*Er
        for m in range(self.N_mu):
            # Velocity is mu[m] / epsilon (if you are solving the epsilon-scaled eqn)
            velocity = self.mu[m] / self.eps 
            z_departure = (z_cell- velocity * dt) % L # This assumes that the left point is zero.
            # 3. Interpolate from the old rho at z_star
            # We use the full z_cell and the row rho[m,:] to interpolate
            rho_[m, :] =  np.interp(z_departure, self.z_cell_ext, np.take(rho[m,:],self.idz,mode= "wrap")) # Periodic Extension
            
            Sigma_1 = ((dFdz-self.mu[m]*dErdz_)-sig_*T**4/self.eps)/Er_tim_eps
            Sigma_2 = (0.5*sig_*T**4/self.eps+1.5*self.mu[m]*(dEdd_Erdz_-self.mu[m]*dFdz))/Er_tim_eps
            
            rho_next[m,:]= (rho_[m, :]+dt*Sigma_2)/(1.0-dt*Sigma_1)
       
        return rho_next
    
    def Full_Iterative_Bacward_Euler(self,rho,Er,F,T, dt):

        """
        Fully iterative Bacward Euler time evolution.
        """
        # rho will stay the same during the iteration process.
        # Compute sources for the moment-temperature system
        # which will stay the same through the whole iterative process.
        q_E, q_F, q_T = self.time_integration.compute_source(Er, F, T, dt)

        # Iteration initialization.

        rho_old = rho
        Er_old  = Er
        F_old   = F
        T_old   = T

        # Perform one iteration to store residual.
        #============================================================================================================================
        Edd_old  = self.quadrature.Eddington_Factor_Periodic(rho_old)
        Er_new, F_new, T_new = self.time_integration.Backward_Euler_moment_temperature(Edd_old, Er_old, F_old, T_old,q_E, q_F, q_T,dt)
        rho_new   = self.time_integration.Semi_Lagrangian_Implicit(rho, Edd_old, Er_new, F_new, T_new ,dt) # 
        # Invariant preservation routines here
        rho_new = self.Invariance_Conservation(rho_new,rho)
        res_0   = self.Compute_Indicator(rho_new,Er_new,T_new,rho_old,Er_old,T_old)
        #============================================================================================================================
        # Update values of the iteration.
        #============================================================================================================================
        rho_old   = rho_new
        Er_old    = Er_new
        F_old     = F_new
        T_old     = T_new
        #============================================================================================================================
        while(True):
            Edd_old  = self.quadrature.Eddington_Factor_Periodic(rho_old)
            Er_new, F_new, T_new = self.time_integration.Backward_Euler_moment_temperature(Edd_old, Er_old, F_old, T_old,q_E, q_F, q_T,dt)
            rho_new   = self.time_integration.Semi_Lagrangian_Implicit(rho, Edd_old, Er_new, F_new, T_new ,dt) # 
            # Invariant preservation routines here
            rho_new = self.Invariance_Conservation(rho_new,rho)
            # Computes indicator to check convergence.
            Indicator=self.Compute_Indicator(rho_new,Er_new,T_new,rho_old,Er_old,T_old)
            if Indicator < self.nonlinear_solver_tol*res_0:
                break
            # Update the values of the iteration
            rho_old   = rho_new
            Er_old    = Er_new
            F_old     = F_new
            T_old     = T_new
        
        rho_next = rho_new
        Er_next  = Er_new
        F_next   = F_new
        T_next   = T_new
        return rho_next, Er_next, F_next, T_next
