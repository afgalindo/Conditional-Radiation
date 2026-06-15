import numpy as np
from scipy import sparse
from scipy.optimize import fsolve
from scipy.optimize import newton
from scipy.sparse.linalg import spsolve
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
        self.nonlinear_solver_tol = 1e-10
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
    
        #================================================== 
    # Construct the sparse derivative matrix D_E for the energy equation.
    def construct_D_E(self):
        inv_eps_dz  = 1 / (self.eps * self.dz)
        idz         = np.arange(self.Nz)
        row         = np.tile(idz, 2)
        col         = np.concatenate((idz, idz + 1))
        data        = inv_eps_dz * np.repeat([-1, 1], self.mesh.Nz)
        self.D_E    = sparse.coo_matrix((data, (row, col)), shape=(self.Nz, self.Nz + 1)).tocsr()

    def construct_sparse_M_D(self, Edd_ext, T_ext, dt):
        """
        Construct the sparse block matrices:
        M_E: Mass matrix for the energy equation.
        M_F: Mass matrix for the flux equation.
        M_T: Mass matrix for the temperature equation.
        D_F: Derivative matrix for the flux equation.

        For now they will depend on the lagged Eddington factor and temperature, 
        but they could be constructed using the current time step values in a nonlinear solver.
        """
        inv_eps_dz  = 1 / (self.eps * self.dz)
        idz            = np.arange(self.Nz)
        Edd            = Edd_ext[self.mesh.idz_int_cell] # Extracting values at the cell interiors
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

        " Construct D_F"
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
        return M_E, M_F, M_T, D_F
    
    def construct_sparse_dB(self, T_prev, T_0, dt):
        """
        dB: Matrix for the linearized temperature terms in the energy equation.
        dB_P: Matrix for the linearized temperature terms in the flux equation.

        """
        sigma_T_prev  = self.sigma(T_prev)
        sigma_T       = sigma_T_prev[self.mesh.idz_int_cell]    #Extracting values at the cell interiors
        
        " Construct dB"
        row_dB  = range(self.Nz)
        col_dB  = range(self.Nz)
        data_dB = 4*sigma_T*T_0**3/self.eps**2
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

    def solve_T(self, M_T, E_next, T_prev, T_0, dt):
        sigma_T = self.sigma(T_prev)
        rhs     = M_T @ E_next + self.Cv * T_prev / dt

        equation = lambda T: self.Cv * T / dt + sigma_T * T**4 / self.eps**2 - rhs
        jacobian = lambda T: self.Cv / dt + 4 * sigma_T * T**3 / self.eps**2

        T_next = newton(equation, T_0, fprime=jacobian, tol=self.nonlinear_solver_tol)
        return T_next    

    def moment_temp_iteration(self, M_E, M_F, M_T, D_F, T_0,E_prev, F_prev, T_prev, dt):
        dB, dB_P = self.construct_sparse_dB(T_prev, T_0, dt)
        # Extract interior values for E, F, and T at the current time step
        E = E_prev[self.mesh.idz_int_cell]
        F = F_prev[self.mesh.idz_int_faces]
        T = T_prev[self.mesh.idz_int_cell]
        # Invert diagonals once
        M_F_inv  = sparse.diags(1.0 / M_F.diagonal(),  format='csr')
        dB_P_inv = sparse.diags(1.0 / dB_P.diagonal(), format='csr')
    
        q_E, q_F, q_T = self.compute_source(E, F, T, dt) #Computes the source term.
    
        S   = M_E - self.D_E @ M_F_inv @ D_F - dB @ dB_P_inv @ M_T   # This is the Schur complement.
        sigma_T   = self.sigma(T)
        rhs = (q_E+sigma_T*T_0**4/self.eps**2) - self.D_E @ M_F_inv @ q_F - dB @ dB_P_inv @ (q_T-(self.Cv*T_0/dt+sigma_T*T_0**4/self.eps**2))   # RHS of the Schur complement.
    
        E_next = spsolve(S, rhs)
        #ml = pyamg.ruge_stuben_solver(S) # Construct the multigrid hierarchy for the Schur complement.
        #print(ml) # Print hierarchy information for the Schur complement solver.
        #E_next = ml.solve(rhs, tol=1e-8, accel='cg') # Solve for E_next using the multigrid solver.
        F_next = M_F_inv @ (q_F - D_F @ E_next)
        T_next = self.solve_T(M_T, E_next, T,T_0, dt)
        return E_next, F_next, T_next

    def Backward_Euler_moment_temperature(self, Edd_prev, T_prev, E_prev, F_prev, dt):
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

        E_0 = E_prev[self.mesh.idz_int_cell]
        F_0 = F_prev[self.mesh.idz_int_faces]
        T_0 = T_prev[self.mesh.idz_int_cell]

        # Construt the sparse matrices M_E, M_F, M_T, D_F based on the lagged Eddington factor and temperature.
        M_E, M_F, M_T, D_F = self.construct_sparse_M_D(Edd_prev, T_prev, dt)

        # Perform the nonlinear iteration to solve for E_next, F_next, and T_next.
        while (True):
            E_new, F_new, T_new = self.moment_temp_iteration(M_E, M_F, M_T, D_F, T_0 , E_prev,F_prev, T_prev,dt)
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

    # I wanna make sure this is useful.
    def Implicit_midpoint(self, Edd_prev, T_prev, E_prev, F_prev, dt):
        "Implicit midpoint method for second-order accuracy in time. It requires two backward Euler steps."
        dt_half = dt/2.0
        E_half, F_half, T_half = self.Backward_Euler_moment_temperature(Edd_prev, T_prev, E_prev, F_prev, dt_half)

        E_next = 2.0*E_half - E_prev
        F_next = 2.0*F_half - F_prev
        T_next = 2.0*T_half - T_prev
        return E_next, F_next, T_next
    
    # Iterative solver for the fully implicit scheme.
    # Solves explicitly for rho using the Semi-Lagrangian method,
    # and a guess of Er, F and T.
    # Then updates Er, F and T using the moment-temperature iteration, and repeats until convergence.
    def Iterative_Implicit_Solver_BE(self, rho_prev, E_prev, F_prev, T_prev,dt):
        # Compute Eddington Factor
        return rho_next, E_next, F_next, T_next
