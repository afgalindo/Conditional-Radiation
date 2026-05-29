import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import inv
#For now we are going to implement a fully implicit scheme (Backward Euler) for 
#the moment-temperature system, given lagged Eddington factor Edd and the Temperaturature.

class TimeIntegration_Implicit:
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
        # Matrices required for Backward Euler Implicit Time Integration
        self.D_E           = None  # Derivative matrix for the energy equation.  
        self.construct_D_E() # Constructs the derivative matrix for the energy equation.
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
    
        #================================================== 
    # Construct the sparse derivative matrix D_E for the energy equation.
    def construct_D_E(self):
        int_cells   = self.mesh.idz_int_cell          # [Ng, Ng+1, ..., Ng+Nz-1]
        N_total     = self.mesh.Nz + 2 * self.mesh.Ng
        inv_eps_dz  = 1 / (self.eps * self.dz)
        row  = np.tile(int_cells, 2)
        col  = np.concatenate((int_cells, int_cells + 1))
        data = inv_eps_dz * np.repeat([-1, 1], self.mesh.Nz)

        self.D_E = coo_matrix((data, (row, col)), shape=(N_total, N_total + 1)).tocsr()


    def construct_sparse_blocks(self, Edd, T, dt):
        """
        Construct the sparse block matrices:
        M_E: Mass matrix for the energy equation.
        M_F: Mass matrix for the flux equation.
        M_T: Mass matrix for the temperature equation.
        D_F: Derivative matrix for the flux equation.
        dB: Matrix for the linearized temperature terms in the energy equation.
        dB_P: Matrix for the linearized temperature terms in the flux equation.
        """
        Nz       = self.mesh.Nz
        Ng       = self.mesh.Ng
        N_total  = Nz + 2 * Ng
        inv_eps_dz  = 1 / (self.eps * self.dz)
        int_cell = self.mesh.idz_int_cell  # [Ng, ..., Ng+Nz-1]
        int_face = self.mesh.idz_int_faces # [Ng, ..., Ng+Nz]
        " Construct M_E"
        #=====================================
        # Compute opacity
        #=====================================
        sigma_T = self.sigma(T)
        #================================
        # Compute Average Opacity at faces
        #================================
        sigma_half    = 0.5*(sigma_T[:-1]+sigma_T[1:])
        #=====================================
        # M_E: Mass matrix for the energy equation
        # Interior block: diagonal entries (1/dt + sigma/eps^2)
        #=====================================
        row_E  = int_cell
        col_E  = int_cell
        data_E = 1.0 / dt + sigma_T[int_cell] / self.eps**2

        # Periodic BC rows: ghost cell 0 <-> interior face Nz
        #                   ghost cell N_total-1 <-> interior face 1
        row_E  = np.concatenate((row_E,  [0,       0,         N_total-1, N_total-1]))
        col_E  = np.concatenate((col_E,  [0,       Nz,        N_total-1, Ng        ]))
        data_E = np.concatenate((data_E, [1.0,    -1.0,        1.0,      -1.0     ]))

        M_E = coo_matrix((data_E, (row_E, col_E)), shape=(N_total, N_total)).tocsr()
        " Construct M_T"
        row_T  = int_cell
        col_T  = int_cell
        data_T = sigma_T[int_cell]/self.eps**2
        # No need to enforce BC.
        M_T = coo_matrix((data_T, (row_T, col_T)), shape=(N_total, N_total)).tocsr()

        " Construct M_F"
  
        row_F  = int_face
        col_F  = int_face
        data_F = 1.0 / dt + sigma_half[int_face] / self.eps**2
        # Periodic BC 
        row_F  = np.concatenate((row_F,  [0,       0,      N_total,    N_total]))
        col_F  = np.concatenate((col_F,  [0,       Nz+Ng,  N_total,    Ng]))
        data_F = np.concatenate((data_F, [1.0,    -1.0,     1.0,      -1.0     ]))
        M_F = coo_matrix((data_F, (row_F, col_F)), shape= (N_total + 1, N_total + 1)).tocsr()

        " Construct D_F"
        #================================
        # Construct the sparse derivative matrix D_F for the flux equation.
        #================================
        row_D   = np.tile(int_face,2)
        col_D   = np.concatenate((int_face-1, int_face))
        data_D  = inv_eps_dz*np.concatenate((-Edd[int_face-1], Edd[int_face]))
        D_F = coo_matrix((data_D, (row_D, col_D)), shape=(N_total + 1, N_total)).tocsr()
        " Construct dB"
        row_dB  = int_cell
        col_dB  = int_cell
        data_dB = 4*sigma_T[int_cell]*T[int_cell]**3/self.eps**2
        dB = coo_matrix((data_dB, (row_dB, col_dB)), shape=(N_total, N_total)).tocsr()
        "Construct dB_P"
        row_dB_P  = np.concatenate((row_dB, [0, N_total-1]))
        col_dB_P  = np.concatenate((col_dB, [0, N_total-1]))
        data_dB_P = self.Cv/dt+ data_dB 
        data_dB_P = np.concatenate((data_dB_P,[1.0,1.0]))
        dB_P = coo_matrix((data_dB_P, (row_dB_P, col_dB_P)), shape=(N_total, N_total)).tocsr()
        return M_E, M_F, M_T, D_F, dB, dB_P
    
    def compute_Schur_Complement(self,Edd,T,dt):
        M_E, M_F, M_T, D_F, dB, dB_P = self.construct_sparse_blocks(Edd,T,dt)
        S = M_E-self.D_E*(inv(M_F))*D_F-dB*inv(dB_P)*M_T
        return S