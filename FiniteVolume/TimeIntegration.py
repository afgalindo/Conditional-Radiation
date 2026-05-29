import numpy as np


class TimeIntegration:
    def __init__(self, quadrature, mesh, staggered_fv, epsilon, Cv, T_incoming, sigma):
        self.quadrature   = quadrature
        self.mu           = self.quadrature.mu
        self.N_mu         = quadrature.N_mu
        self.mesh         = mesh 
        self.z_int_cell   = mesh.z_cell[mesh.idz_int_cell]
        self.z_int_face   = mesh.z_face[mesh.idz_int_faces]
        self.dz           = self.mesh.dz
        self.staggered_fv = staggered_fv
        self.eps          = epsilon
        self.Cv           = Cv
        self.sigma        = sigma #Cross-section
        self.T_in         = T_incoming # Incoming temperature for boundary conditions
    
    def compute_dt(self, current_time, Time):
       # Warning: with the 1/eps^2 scaling in your residuals, 
       # you may need an even smaller CFL (e.g., cfl * eps**2)  
       dt = 0.00000001*self.dz**2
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
    
    def compute_IMEX(self, Edd, Er,F,T,dt):
        #----------------------------------
        # New variables
        #----------------------------------
        Er_next= np.zeros_like(Er)
        F_next = np.zeros_like(F)
        T_next = np.zeros_like(T) 
        #-----------------------------------
        # Step 1: Compute all the residuals. 
        #-----------------------------------
        res_Er = self.staggered_fv.Compute_Residual_Er(Er,F, self.eps)
        res_F  = self.staggered_fv.Compute_Residual_F(Er, F, Edd, self.eps)
        #====================================
        # Evolve F
        #====================================
        # Compute average oppacity 
        #=====================================
        sigma_T       = self.sigma(T)
        sigma_half    = 0.5*(sigma_T[:-1]+sigma_T[1:])

        #=====================================
        # Evolve F
        #=====================================
        F_next[1:-1]     = (F[1:-1]+dt*res_F[1:-1])/(1.0+dt*sigma_half/self.eps**2)
        #=====================================
        # Evolve Er and T
        #=====================================
        Er_int = Er +dt*res_Er
        Er_next, T_next = self.staggered_fv.Implicit_Er_T_solve(Er_int,T,sigma_T,dt,self.eps,self.Cv)
        #=====================================
        # Enforce Markshaw wave BC
        #=====================================
        self.staggered_fv.Enforce_Periodic_BC_cell(Er_next)
        self.staggered_fv.Enforce_Periodic_BC_cell(T_next)
        self.staggered_fv.Enforce_Periodic_BC_face(F_next)
        #self.staggered_fv.Enforce_MW_BC(Er_next,F_next,self.T_in)
        return Er_next, F_next, T_next
    
    # Here we are going to implement first a Backward Euler method for 
    # the moment-temperature system, given the Eddinton factor Edd.
    # The parameters are the previous Eddington factor, 
    def Bacward_Euler_Moment_Temp(self, Edd, Er, F, T, dt):
        #====================================
        # Compute average oppacity 
        #=====================================
        sigma_T       = self.sigma(T)
        sigma_half    = 0.5*(sigma_T[:-1]+sigma_T[1:])
        #=====================================
        # Evolve Er, F and T
        #=====================================
        Er_next, F_next, T_next = self.staggered_fv.Fully_Implicit_Moment_Temperature(Er,T,sigma_T, sigma_half,dt,self.eps,self.Cv)
        #=====================================
        # Enforce BOundary conditions
        #=====================================
        self.staggered_fv.Enforce_Periodic_BC_cell(Er_next)
        self.staggered_fv.Enforce_Periodic_BC_cell(T_next)
        self.staggered_fv.Enforce_Periodic_BC_face(F_next)
        return Er_next, F_next, T_next
    
    def Implicit_Mid_Point_Moment_Temp(self, Edd, Er, F, T, dt):
        #=====================================
        # Evolve Er, F and T
        #=====================================
        Er_half, F_half, T_half = self.Bacward_Euler_Moment_Temp(Edd, Er, F, T, 0.5*dt)
        #=====================================
        # Final Step
        #=====================================
        Er_next = 2.0*Er_half- Er
        F_next  = 2.0*F_half - F
        T_next  = 2.0*T_half - T    
        #=====================================
        # Enforce BOundary conditions
        #=====================================
        # For now periodic
        #======================================
        self.staggered_fv.Enforce_Periodic_BC_cell(Er_next)
        self.staggered_fv.Enforce_Periodic_BC_cell(T_next)
        self.staggered_fv.Enforce_Periodic_BC_face(F_next)

        return Er_next, F_next, T_next