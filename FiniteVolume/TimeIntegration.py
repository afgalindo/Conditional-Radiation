import numpy as np

class TimeIntegration:
    def __init__(self, mesh, staggered_fv, epsilon, Cv):
        self.mesh         = mesh 
        self.dz           = self.mesh.dz
        self.staggered_fv = staggered_fv
        self.eps          = epsilon
        self.Cv           = Cv
    
    def compute_dt(self, current_time, Time):
       # Warning: with the 1/eps^2 scaling in your residuals, 
       # you may need an even smaller CFL (e.g., cfl * eps**2)
       cfl = 0.001  
       dt = cfl * self.dz
       if current_time + dt > Time:
           dt = Time - current_time
       return dt
    
    def compute_RK(self, Er, F, T, dt):
        #------------------------------------------------------------------
        # Stage 1 [Predictor at t^{N+1/2}]
        #------------------------------------------------------------------
        res_Er, res_T = self.staggered_fv.Compute_Residual_Centers(Er, F, T, self.eps, self.Cv)
        res_F         = self.staggered_fv.Compute_Residual_Faces(Er, F, T, self.eps)
        
        # Midpoint update: Er^{n+1/2} = Er^n + 0.5 * dt * residual
        Er_half = Er + 0.5 * dt * res_Er
        F_half  = F  + 0.5 * dt * res_F
        T_half  = T  + 0.5 * dt * res_T
        
        # Enforce boundary conditions for the half-step
        self.staggered_fv.Enforce_Periodic_BC(Er_half, F_half, T_half)
        
        #------------------------------------------------------------------
        # Stage 2 [Corrector at t^{N+1}]
        #------------------------------------------------------------------
        # Re-evaluate residuals at the midpoint state
        res_Er_new, res_T_new = self.staggered_fv.Compute_Residual_Centers(Er_half, F_half, T_half, self.eps, self.Cv)
        res_F_new             = self.staggered_fv.Compute_Residual_Faces(Er_half, F_half, T_half, self.eps)
        
        # Final update: Er^{n+1} = Er^n + dt * residual_at_half
        Er_next = Er + dt * res_Er_new
        F_next  = F  + dt * res_F_new
        T_next  = T  + dt * res_T_new
        
        # Enforce final boundary conditions
        self.staggered_fv.Enforce_Periodic_BC(Er_next, F_next, T_next)
        
        return Er_next, F_next, T_next