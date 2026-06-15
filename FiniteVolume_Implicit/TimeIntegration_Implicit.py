import numpy as np
from scipy import sparse
from scipy.optimize import fsolve
from scipy.optimize import newton
from scipy.sparse.linalg import spsolve

class TimeIntegration_Implicit:
    def __init__(self, quadrature, mesh, staggered_fv, epsilon, Cv, T_incoming, sigma):
        self.quadrature   = quadrature
        self.mu           = self.quadrature.mu
        self.N_mu         = quadrature.N_mu
        self.mesh         = mesh 
        self.Nz           = mesh.Nz
        self.z_int_cell   = mesh.z_cell[mesh.idz_int_cell]
        self.z_int_face   = mesh.z_face[mesh.idz_int_faces]
        self.dz           = self.mesh.dz
        self.staggered_fv = staggered_fv
        self.eps          = epsilon
        self.Cv           = Cv
        self.sigma        = sigma #Cross-section
        self.T_in         = T_incoming # Incoming temperature for boundary conditions
        # Matrices required for Backward Euler Implicit Time Integration
        self.D_E           = None  # Derivative matrix for the energy equation.  
        self.construct_D_E() # Constructs the derivative matrix for the energy equation.
        # Tolerance for nonlinear solvers
        self.nonlinear_solver_tol = 1e-6
    def compute_dt(self, current_time, Time):
       # Warning: with the 1/eps^2 scaling in your residuals, 
       # you may need an even smaller CFL (e.g., cfl * eps**2)  
       dt = 0.005#0.1*self.dz**2
       if current_time + dt > Time:
           dt = Time - current_time
       return dt
    
    def Semi_Lagrangian_Evol(self, rho, Edd, Er, F, T ,dt):
        """
        Solves rho_t + mu*rho_z = Source
        rho: matrix of shape (N_mu, N_cells + 2*Ng)
        """
        rho_next = np.zeros_like(rho)
        rho_     = np.zeros_like(rho)
        # We want to update the interior cells
        z_int             = self.z_int_cell 
        z_fac             = self.mesh.z_face#self.z_int_face
        c_idz             = self.mesh.idz_int_cell
        f_idz             = self.mesh.idz_int_faces
        L                 = self.mesh.interval_length
        dErdz             = np.zeros_like(F)
        dEdd_Erdz         = np.zeros_like(F)
        dFdz              = np.zeros_like(Er)
        dErdz[f_idz]      = self.staggered_fv.grad_int(Er)
        dEdd_Erdz[f_idz]  = self.staggered_fv.grad_int(Edd*Er)
        dFdz[c_idz]       = self.staggered_fv.grad_face(F)  
        #Enforce Periodic Boundary Condition
        self.staggered_fv.Enforce_Periodic_BC_face(dErdz)
        self.staggered_fv.Enforce_Periodic_BC_face(dEdd_Erdz)
        self.staggered_fv.Enforce_Periodic_BC_cell(dFdz)
        
        for m in range(self.N_mu):
            # Velocity is mu[m] / epsilon (if you are solving the epsilon-scaled eqn)
            velocity = self.mu[m] / self.eps 
            z_departure = (z_int- velocity * dt) % L # This assumes that the left point is zero.
            z_src       =(z_int- velocity * dt) % L # Points that in the source will be evaluated
            # 3. Interpolate from the old rho at z_star
            # We use the full z_cell and the row rho[m,:] to interpolate

            rho_next[m, self.mesh.idz_int_cell] = np.interp(
                z_departure, 
                self.mesh.z_cell, 
                rho[m, :]
            )

            rho_[m, self.mesh.idz_int_cell] = np.interp(
               z_src, 
               self.mesh.z_cell, 
               rho[m, :]
            )

            Er_        = np.interp(z_src, self.mesh.z_cell,Er)
            T_         = np.interp(z_src, self.mesh.z_cell,T)
            sig_       = np.interp(z_src, self.mesh.z_cell,self.sigma(T))
            dErdz_     = np.interp(z_src, self.mesh.z_face,dErdz)
            dEdd_Erdz_ = np.interp(z_src, self.mesh.z_face,dEdd_Erdz)
            dF_dz_     = np.interp(z_src, self.mesh.z_cell,dFdz)

            source     = sig_*T_**4*(0.5-rho_[m,self.mesh.idz_int_cell])/self.eps
            source     += rho_[m,self.mesh.idz_int_cell]*(dF_dz_-self.mu[m]*dErdz_)
            source     += 1.5*self.mu[m]*(dEdd_Erdz_-self.mu[m]*dF_dz_)   
            source     /= (self.eps*Er_)

            rho_next[m,self.mesh.idz_int_cell] += dt*source

        # CONSERVATION OF INVARIANTS STEP HERE
        dL        = rho_next-rho           
        dL        = self.quadrature.Project_Residual(dL)
        rho_next  = rho+dL
        # BOUNDARY CONDITIONS ENFORCED HERE
        self.staggered_fv.Enforce_Periodic_BC_rho(rho_next)
        return rho_next
    
    # Conservation routine here:
    # CONSERVATION OF INVARIANTS FROM PREVIOUS STEP HERE:
    # rho_prev is the previous step.
    def Conservation_Invariants(self, rho,rho_prev):
        dL        = rho-rho_prev           
        dL        = self.quadrature.Project_Residual(dL)
        rho       = rho+dL
        return rho
    #================================================== 
    # Construct the sparse derivative matrix D_E for the energy equation.
    def construct_D_E(self):
        inv_eps_dz  = 1 / (self.eps * self.dz)
        idz         = np.arange(self.Nz)
        row         = np.tile(idz, 2)
        col         = np.concatenate((idz, idz + 1))
        data        = inv_eps_dz * np.repeat([-1, 1], self.mesh.Nz)
        self.D_E    = sparse.coo_matrix((data, (row, col)), shape=(self.Nz, self.Nz + 1)).tocsr()

    def construct_sparse_M(self,T_ext, dt):
        """
        Construct the sparse block matrices:
        M_E: Mass matrix for the energy equation.
        M_F: Mass matrix for the flux equation.
        M_T: Mass matrix for the temperature equation.

        They will depend on the lagged temperature, 
        """
        idz            = np.arange(self.Nz)
        #=====================================
        # Compute opacity
        #=====================================
        sigma_T_ext    = self.sigma(T_ext)
        sigma_half     = 0.5*(sigma_T_ext[:-1]+sigma_T_ext[1:])
        sigma_T        = sigma_T_ext[self.mesh.idz_int_cell]    #Extracting values at the cell interiors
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
  
        row_F  = range(self.Nz+1)
        col_F  = range(self.Nz+1)
        data_F = 1.0 / dt + sigma_half/self.eps**2
        M_F = sparse.coo_matrix((data_F, (row_F, col_F)), shape= (self.Nz + 1, self.Nz + 1)).tocsr()
        
        return M_E, M_F, M_T
    
    def construct_sparse_D_F(self,Edd_ext):
        """
        Construct the sparse block matrices:
        D_F: Derivative matrix for the flux equation.

        They will depend on the lagged Eddington factor and temperature, 
        """
        inv_eps_dz  = 1 / (self.eps * self.dz)
        Edd            = Edd_ext[self.mesh.idz_int_cell] # Extracting values at the cell interiors

        #================================
        # Construct the sparse derivative matrix D_F for the flux equation.
        #================================
        " Construct D_F"
        idz_face = np.arange(self.Nz + 1)
        col_Dp1  = (idz_face - 1) % self.Nz
        col_Dp2  = (idz_face    ) % self.Nz
        row_D    = np.tile(idz_face, 2)
        col_D    = np.concatenate((col_Dp1, col_Dp2))
        data_D   = inv_eps_dz * np.concatenate((-Edd[col_Dp1], Edd[col_Dp2]))
        D_F      = sparse.coo_matrix((data_D, (row_D, col_D)), shape=(self.Nz + 1, self.Nz)).tocsr()
        return D_F
    
    def construct_sparse_dB(self, T_lag, T_prev, dt):
        """
        dB: Matrix for the linearized temperature terms in the energy equation.
        dB_P: Matrix for the linearized temperature terms in the flux equation.

        """
        sigma_T = self.sigma(T_lag)
        #sigma_T     = sigma_T_lag[self.mesh.idz_int_cell]    #Extracting values at the cell interiors
        
        " Construct dB"
        row_dB  = range(self.Nz)
        col_dB  = range(self.Nz)
        data_dB = 4*sigma_T*T_prev**3/self.eps**2
        dB = sparse.coo_matrix((data_dB, (row_dB, col_dB)), shape=(self.Nz, self.Nz)).tocsr()
        "Construct dB_P"
        data_dB_P = self.Cv/dt+ data_dB 
        dB_P = sparse.coo_matrix((data_dB_P, (row_dB, col_dB)), shape=(self.Nz, self.Nz)).tocsr()
        return  dB, dB_P
    
    def compute_Schur_Complement(self, M_E, M_F, M_T, D_F, dB, dB_P):
        
        # Invert diagonals efficiently
        M_F_inv = sparse.diags(1.0 / M_F.diagonal(), format='csr')
        dB_P_inv = sparse.diags(1.0 / dB_P.diagonal(), format='csr')
        
        # Matrix multiplication using @
        term1 = self.D_E @ M_F_inv @ D_F
        term2 = dB @ dB_P_inv @ M_T
        
        S = M_E - term1 - term2
        return S # Returns Schur complement.
    
    def compute_source(self, E, F, T,dt):
        # Compute the source term for the energy equation       
        q_E = E/dt 
        q_F = F/dt
        q_T = self.Cv*T/dt 
        return q_E, q_F, q_T

    def solve_T(self, M_T, q_T, T_lag, T_prev, E_next, dt):
        sigma_T = self.sigma(T_lag)
        rhs     = M_T @ E_next + q_T

        equation = lambda T: self.Cv * T / dt + sigma_T * T**4 / self.eps**2 - rhs
        jacobian = lambda T: self.Cv / dt + 4 * sigma_T * T**3 / self.eps**2

        T_next = newton(equation, T_prev, fprime=jacobian, tol=self.nonlinear_solver_tol)
        return T_next     
    def moment_temp_iteration(self, M_E, M_F, M_T, D_F, q_E, q_F, q_T, T_lag, T_prev, dt):
        """
        T_prev is the temperature in the previous iteration.
        """
        dB, dB_P = self.construct_sparse_dB(T_lag, T_prev, dt)
        # Extract interior values lagged
        #T_lag_ = T_lag[self.mesh.idz_int_cell]
        sigma_T   = self.sigma(T_lag)
        # Extract interior values for E, F, and T at the current iterationx
        # Invert diagonals once
        M_F_inv  = sparse.diags(1.0 / M_F.diagonal(),  format='csr')
        dB_P_inv = sparse.diags(1.0 / dB_P.diagonal(), format='csr')
        # Computes Schur complement.
        S   = M_E - self.D_E @ M_F_inv @ D_F - dB @ dB_P_inv @ M_T   # This is the Schur complement.
        rhs = (q_E+sigma_T*T_prev**4/self.eps**2) - self.D_E @ M_F_inv @ q_F - dB @ dB_P_inv @ (q_T-(self.Cv*T_prev/dt+sigma_T*T_prev**4/self.eps**2))   # RHS of the Schur complement.
    
        E_next = spsolve(S, rhs)
        F_next = M_F_inv @ (q_F - D_F @ E_next)
        T_next = self.solve_T(M_T, q_T,T_lag, T_prev,E_next,dt)
        return E_next, F_next, T_next

    def solve_Backward_Euler_moment_temperature(self, M_E, M_F, M_T, q_E, q_F, q_T, Edd_new, T_lag, E_prev, F_prev, T_prev, dt):
        """
        Evolve the moment-temperature system using a
        fully implict scheme (Backward Euler) for one time step.
        
        @Parameters: 
        M_E: Mass matrix E
        M_F: Mass matrix F
        M_T: Mass matrix T
        Edd_new:Eddington factor computed.
        q_E: Precomputed sources from lagged data.
        q_F: ""
        q_T: ""
        T_lag:  Is the lagged temperature, for the cross-sections.
        T_prev: Temperature at the previous iteration.
        E_prev: Energy at the previous iteration.
        F_prev: Flux at the previous iteration.
        dt: Time step size.
        """
        # For the first iteration, we can use the previous time step values as the initial guess.
        T_lg= T_lag[self.mesh.idz_int_cell]
        E_0 = E_prev[self.mesh.idz_int_cell]
        T_0 = T_prev[self.mesh.idz_int_cell]

        # Construt the sparse matrix D_F based on the new Eddington factor.
        D_F = self.construct_sparse_D_F(Edd_new)
   
        # Perform the nonlinear iteration to solve for E_next, F_next, and T_next.
        while (True):
            E_new, F_new, T_new = self.moment_temp_iteration(M_E, M_F, M_T, D_F, q_E, q_F, q_T, T_lg, T_0,dt)
            # Check for convergence using the L2 norm of the difference between successive iterates.
            E_error   = self.staggered_fv.L2_norm_center(E_new - E_0)
            T_error   = self.staggered_fv.L2_norm_center(T_new - T_0)

            Indicator = np.sqrt(E_error**2 + T_error**2)  
            #print(f"Nonlinear iteration indicator: {Indicator:.2e}")

            if Indicator < self.nonlinear_solver_tol:
                break

            # Update the previous iterates for the next iteration.
            E_0 = E_new
            F_0 = F_new
            T_0 = T_new

        E_next = np.zeros_like(E_prev)
        F_next = np.zeros_like(F_prev)
        T_next = np.zeros_like(T_prev)
        
        E_next[self.mesh.idz_int_cell] = E_new
        F_next[self.mesh.idz_int_faces] = F_new
        T_next[self.mesh.idz_int_cell] = T_new

        self.staggered_fv.Enforce_Periodic_BC_cell(E_next)
        self.staggered_fv.Enforce_Periodic_BC_face(F_next)
        self.staggered_fv.Enforce_Periodic_BC_cell(T_next)
        return E_next, F_next, T_next

    def Backward_Euler_Step(self, Edd, Er, F, T ,dt):
        Er_prev = Er[self.mesh.idz_int_cell]
        F_prev  = F[self.mesh.idz_int_faces]
        T_lag   = T
        T_prev  = T[self.mesh.idz_int_cell]
        q_E, q_F, q_T = self.compute_source(Er_prev, F_prev, T_prev,dt)
        M_E, M_F, M_T = self.construct_sparse_M(T_lag,dt)
        Er_next, F_next, T_next=self.solve_Backward_Euler_moment_temperature(M_E, M_F, M_T, q_E, q_F, q_T, Edd, T_lag, Er_prev, F_prev, T_prev, dt)
        return Er_next, F_next, T_next
    # I wanna make sure this is useful.
    def Implicit_midpoint(self, Edd_prev, T_prev, E_prev, F_prev, dt):
        "Implicit midpoint method for second-order accuracy in time. It requires two backward Euler steps."
        dt_half = dt/2.0
        E_half, F_half, T_half = self.Backward_Euler_moment_temperature(Edd_prev, T_prev, E_prev, F_prev, dt_half)

        E_next = 2.0*E_half - E_prev
        F_next = 2.0*F_half - F_prev
        T_next = 2.0*T_half - T_prev
        return E_next, F_next, T_next
    #==========================================================
    # Fully implicit scheme here.
    #==========================================================
    # Implicit solve SL method
    # sig_ lag is the lagged oppacity at time $n$ # Put it back again later.
    def Semi_Lagrangian_Implicit(self, sig_lag ,rho, Edd, Er, F, T ,dt):
        """
        Solves rho_t + mu*rho_z = Source. Implicitly.
        Note: This is for periodic BC.
        rho: matrix of shape (N_mu, N_cells + 2*Ng)
        """
        rho_next = np.zeros_like(rho)
        rho_     = np.zeros_like(rho)
        # We want to update the interior cells
        z_int             = self.z_int_cell 
        c_idz             = self.mesh.idz_int_cell
        f_idz             = self.mesh.idz_int_faces
        L                 = self.mesh.interval_length
        # Computing quantities to compute the Source term.
        dErdz             = np.zeros_like(F)
        dEdd_Erdz         = np.zeros_like(F)
        dFdz              = np.zeros_like(Er)
        dErdz[f_idz]      = self.staggered_fv.grad_int(Er)
        dEdd_Erdz[f_idz]  = self.staggered_fv.grad_int(Edd*Er)
        dFdz[c_idz]       = self.staggered_fv.grad_face(F)  
        #Enforce Periodic Boundary Condition
        self.staggered_fv.Enforce_Periodic_BC_face(dErdz)
        self.staggered_fv.Enforce_Periodic_BC_face(dEdd_Erdz)
        self.staggered_fv.Enforce_Periodic_BC_cell(dFdz)
        # Er, T and dFdz are already on the centered
        # Need to interpolate at the center 
        # dErdz and dEdd_Erdz.
        dErdz_     = np.interp(z_int, self.mesh.z_face,dErdz)
        dEdd_Erdz_ = np.interp(z_int, self.mesh.z_face,dEdd_Erdz)
        dF_dz_     = np.interp(z_int, self.mesh.z_cell,dFdz)
        # Let's take the interior values of Er and T
        Er_  = Er[c_idz]
        T_   = T[c_idz]
        sig_ = sig_lag[c_idz] 
        #sig_ = self.sigma(T_)
        
        #Useful value here.
        Er_tim_eps = (self.eps*Er_)

        for m in range(self.N_mu):
            # Velocity is mu[m] / epsilon (if you are solving the epsilon-scaled eqn)
            velocity = self.mu[m] / self.eps 
            z_departure = (z_int- velocity * dt) % L # This assumes that the left point is zero.
            # 3. Interpolate from the old rho at z_star
            # We use the full z_cell and the row rho[m,:] to interpolate
            rho_[m, self.mesh.idz_int_cell] = np.interp(
                z_departure, 
                self.mesh.z_cell, 
                rho[m, :]
            )
            Sigma_1 = ((dF_dz_-self.mu[m]*dErdz_)-sig_*T_**4/self.eps)/Er_tim_eps
            Sigma_2 = (0.5*sig_*T_**4/self.eps+1.5*self.mu[m]*(dEdd_Erdz_-self.mu[m]*dF_dz_))/Er_tim_eps
            
            rho_next[m,self.mesh.idz_int_cell]= (rho_[m, self.mesh.idz_int_cell]+dt*Sigma_2)/(1.0-dt*Sigma_1)
       
        # Conservation of invariants here.
        rho_next  = self.Conservation_Invariants(rho_next,rho)
        # BOUNDARY CONDITIONS ENFORCED HERE
        self.staggered_fv.Enforce_Periodic_BC_rho(rho_next)
        return rho_next

    # @param tol is the convergence tolerance for our iteration
    def Iterative_rho_moment_step(self, rho, Er, F, T,dt, tol=10.0**(-6)):
        # Compute oppacity (This will remain lagged through each time step and iterations)
        T_lg     = T # I am used this lagged temprature throught the code.
        sig_lag  = self.sigma(T_lg)
        # Compute sources for moment_system.
        q_E, q_F, q_T= self.compute_source(Er[self.mesh.idz_int_cell], F[self.mesh.idz_int_faces], T[self.mesh.idz_int_cell],dt)
        # Compute sparse matrices that use the lagged temperature
        M_E, M_F, M_T = self.construct_sparse_M(T, dt)
        #================================
        # Extracting values for iteration
        #=================================
        rho_0 = rho
        Er_0  = Er
        F_0   = F
        T_0   = T
        Edd_0 = self.quadrature.Eddington_Factor_Periodic(rho_0)
        
        while(True):
            rho_new = self.Semi_Lagrangian_Implicit(sig_lag, rho_0, Edd_0, Er_0, F_0, T_0, dt)
            Edd_new = self.quadrature.Eddington_Factor_Periodic(rho_new)
            Er_new, F_new, T_new = self.Backward_Euler_moment_temperature(M_E, M_F, M_T, q_E, q_F, q_T, Edd_new, T_lg, Er_0, F_0, T_0, dt)
            # Indicator of convergence 
            Indicator = self.staggered_fv.L2_norm_center(Edd_new[self.mesh.idz_int_cell]-Edd_0[self.mesh.idz_int_cell])
            if Indicator < tol:
                break
            
            rho_0 = rho_new
            Edd_0 = Edd_new
            Er_0  = Er_new
            F_0   = F_new
            T_0   = T_new 

        rho_next = np.zeros_like(rho)
        Er_next = np.zeros_like(Er)
        F_next = np.zeros_like(F)
        T_next = np.zeros_like(T)
        

        rho_next = rho_new
        Er_next  = Er_new
        F_next   = F_new
        T_next   = T_new

        self.staggered_fv.Enforce_Periodic_BC_rho(rho_next)
        self.staggered_fv.Enforce_Periodic_BC_cell(Er_next)
        self.staggered_fv.Enforce_Periodic_BC_face(F_next)
        self.staggered_fv.Enforce_Periodic_BC_cell(T_next)

        return rho_next, Er_next, F_next, T_next