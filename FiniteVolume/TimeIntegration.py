import numpy as np

class TimeIntegration:
    def __init__(self, quadrature, mesh, staggered_fv, epsilon, Cv, T_incoming, sigma):
        self.quadrature   = quadrature
        self.mu           = self.quadrature.mu
        self.N_mu         = quadrature.N_mu
        self.mesh         = mesh 
        self.z_int_cell   = mesh.z_cell[mesh.idz_int_cell]
        self.dz           = self.mesh.dz
        self.staggered_fv = staggered_fv
        self.eps          = epsilon
        self.Cv           = Cv
        self.sigma        = sigma #Cross-section
        self.T_in         = T_incoming # Incoming temperature for boundary conditions
    
    def compute_dt(self, current_time, Time):
       # Warning: with the 1/eps^2 scaling in your residuals, 
       # you may need an even smaller CFL (e.g., cfl * eps**2)  
       dt = self.dz**2
       if current_time + dt > Time:
           dt = Time - current_time
       return dt
    
    def Semi_Lagrangian_Evol(self, rho, dt):
        """
        Solves rho_t + mu*rho_z = 0
        rho: matrix of shape (N_mu, N_cells + 2*Ng)
        """
        rho_next = np.zeros_like(rho)
        # We want to update the interior cells
        z_arrival = self.z_int_cell 
        L = self.mesh.interval_length
        
        for m in range(self.N_mu):
            # 1. Find the departure point: z* = z_arrival - velocity * dt
            # Velocity is mu[m] / epsilon (if you are solving the epsilon-scaled eqn)
            velocity = self.mu[m] / self.eps 
            z_departure = (z_arrival - velocity * dt) % self.mesh.left_boundary # This assumes that the left point is zero.
            
            # 2. Apply Periodic BCs: wrap the departure point back into [left, right]
            # Adjusting for the shift if your left boundary is not 0
            #z_star_wrapped = (z_departure - self.mesh.left_boundary) % L + self.mesh.left_boundary
            
            # 3. Interpolate from the old rho at z_star
            # We use the full z_cell and the row rho[m,:] to interpolate
            rho_next[m, self.mesh.idz_int_cell] = np.interp(
                z_departure, 
                self.mesh.z_cell, 
                rho[m, :]
            )
            
        # 4. Update ghost cells for periodicity (if applicable)
        # If your mesh is purely periodic, you'd sync rho_next[0] and rho_next[-1] here
            self.staggered_fv.Enforce_Periodic_BC_rho(rho_next)
        return rho_next
    
    def compute_IMEX(self, Er,F,T,dt):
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
        res_F  = self.staggered_fv.Compute_Residual_F(Er, F, self.eps)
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
        self.staggered_fv.Enforce_MW_BC(Er_next,F_next,self.T_in)
        return Er_next, F_next, T_next
    
    # def compute_RK(self, Er, F, T, dt):
    #     #------------------------------------------------------------------
    #     # Stage 1 [Predictor at t^{N+1/2}]
    #     #------------------------------------------------------------------
    #     res_Er  = self.staggered_fv.Compute_Residual_Er(Er, F, T, self.eps)
    #     res_T   = self.staggered_fv.Compute_Residual_T(Er, T, self.eps, self.Cv)
    #     res_F   = self.staggered_fv.Compute_Residual_F(Er, F, T, self.eps)
        
    #     # Midpoint update: Er^{n+1/2} = Er^n + 0.5 * dt * residual
    #     Er_half = Er + 0.5 * dt * res_Er
    #     F_half  = F  + 0.5 * dt * res_F
    #     T_half  = T  + 0.5 * dt * res_T
        
    #     # Enforce boundary conditions for the half-step
    #     self.staggered_fv.Enforce_Periodic_BC(Er_half, F_half, T_half)
        
    #     #------------------------------------------------------------------
    #     # Stage 2 [Corrector at t^{N+1}]
    #     #------------------------------------------------------------------
    #     # Re-evaluate residuals at the midpoint state
    #     res_Er_new = self.staggered_fv.Compute_Residual_Er(Er_half, F_half, T_half, self.eps, self.Cv)
    #     res_T_new  = self.staggered_fv.Compute_Residual_T(Er_half, F_half, T_half, self.eps, self.Cv)
    #     res_F_new  = self.staggered_fv.Compute_Residual_F(Er_half, F_half, T_half, self.eps)
        
    #     # Final update: Er^{n+1} = Er^n + dt * residual_at_half
    #     Er_next = Er + dt * res_Er_new
    #     F_next  = F  + dt * res_F_new
    #     T_next  = T  + dt * res_T_new
        
    #     # Enforce final boundary conditions
    #     self.staggered_fv.Enforce_Periodic_BC(Er_next, F_next, T_next)
        
    #     return Er_next, F_next, T_next