import numpy as np
from Basis import Basis
from Mesh import Mesh 
from GLobatto_Quadrature import GLobatto_Quadrature
from GLegendre_Quadrature import GLegendre_Quadrature
from Residual import Residual


class DGSolver:
    def __init__(self,mesh,quadrature_in_x,basis,quadrature_in_mu):
        # Physical space discretization
        self.mesh=mesh
        self.N_x=self.mesh.N_x
        self.quadrature_in_x=quadrature_in_x
        self.basis=basis
        self.nBas=self.basis.N_quad
        #self.Number_quad_points_in_x=self.nBas
        #Phase space discretization
        self.quadrature_in_mu=quadrature_in_mu 
        self.N_quad=self.quadrature_in_mu.N_quad    
        #self.mu, self.omega=self.quadrature.return_quadrature()              
        self.residual=Residual(mesh,quadrature_in_x,basis,quadrature_in_mu) #Create the residual object.)
        #Projection Matrices
        #self.Projec_Matrix = np.zeros((self.N_quad,self.N_quad))
        #self.Initialize_Projection_Matrix()

    #Computes dt in each time step.
    def compute_dt(self,current_time, Time):
       cfl = 0.01/(2.0*self.nBas+1.0)  #CFL constant
       dt = cfl * self.mesh.dx# define delta_t
       if current_time + dt > Time:
           dt = Time - current_time
       return dt

    def compute_RK(self,rho,Er,F,Time,dt): # runge-kutta TVD3 RK 
        #------------------------------------------------------------------
        # Compute Eddington factor                                         
        #------------------------------------------------------------------
        eddington =self.residual.Compute_Eddington_factor(rho)
        self.residual.enforce_periodic_BC(eddington)
        #------------------------------------------------------------------
        # RK-step                                                         #
        #------------------------------------------------------------------
        residual_rho = self.residual.Compute_Residual_rho(rho, eddington, Er, F)
        #residual_rho = self.Correct_residual_rho(residual_rho)
        #------------------------------------------------------------------
        #residual_Er, residual_F = self.residual.Compute_Residuals_Er_and_F(eddington, Er,F,Time)
        #------------------------------------------------------------------
        rho_1 = rho + dt*residual_rho
        #Er_1 = Er + dt*residual_Er
       # F_1  = F + dt*residual_F
        
        # Enforce boundary conditions
        #self.residual.enforce_periodic_BC(Er_1)
        #self.residual.enforce_periodic_BC(F_1)
        for b in range(self.N_quad):
            self.residual.enforce_periodic_BC(rho_1[b,:])
        #------------------------------------------------------------------
        #Er[:] = Er_1
        #F[:] = F_1
        #rho[:,:] = rho_1
        #------------------------------------------------------------------
        #return rho, Er, F
        # # #t_1 = current_time + dt
        #------------------------------------------------------------------
        # RK step 2
        #------------------------------------------------------------------
        # eddington_1 = self.residual.Compute_Eddington_factor(rho)
        # self.residual.enforce_periodic_BC(eddington_1)
        # #------------------------------------------------------------------
        residual_rho_1 = self.residual.Compute_Residual_rho(rho_1, eddington, Er, F)
        # #residual_rho_1 = self.Correct_residual_rho(residual_rho_1)
        # #------------------------------------------------------------------
        # #residual_Er_1, residual_F_1 = self.residual.Compute_Residuals_Er_and_F(eddington_1, Er_1,F_1)
        # #------------------------------------------------------------------
        rho_2 = 0.75*rho + 0.25*rho_1 + 0.25*dt*residual_rho_1
        # #-----------------------------------------------------------------
        # #Er_2 = 0.75*Er + 0.25*Er_1 + 0.25*dt*residual_Er_1
        # #------------------------------------------------------------------
        # #F_2  =  0.75*F + 0.25*F_1 + 0.25*dt*residual_F_1
        # #------------------------------------------------------------------
        # # Enforce boundary conditions
        # #self.residual.enforce_periodic_BC(Er_2)
        # #self.residual.enforce_periodic_BC(F_2)

        for b in range(self.N_quad):
              self.residual.enforce_periodic_BC(rho_2[b,:])
        # #t_2=current_time+0.5*dt
        # #------------------------------------------------------------------
        # # RK step 3
        # #------------------------------------------------------------------
        #eddington_2 = self.residual.Compute_Eddington_factor(rho)
        self.residual.enforce_periodic_BC(eddington)
        # #------------------------------------------------------------------
        residual_rho_2 = self.residual.Compute_Residual_rho(rho_2, eddington, Er, F)
        # # residual_rho_2 = self.Correct_residual_rho(residual_rho_2)
        # #------------------------------------------------------------------
        # #residual_Er_2, residual_F_2 = self.residual.Compute_Residuals_Er_and_F(eddington_2, Er_2,F_2)
        # #------------------------------------------------------------------
        rho_next = (1.0/3.0)*rho + (2.0/3.0)*rho_2 + (2.0/3.0)*dt*residual_rho_2
        # #Er_next = (1.0/3.0)*Er + (2.0/3.0)*Er_2 + (2.0/3.0)*dt*residual_Er_2
        # #------------------------------------------------------------------
        # #F_next  = (1.0/3.0)*F + (2.0/3.0)*F_2 + (2.0/3.0)*dt*residual_F_2
        # #------------------------------------------------------------------
        # # Enforce boundary conditions
        # #self.residual.enforce_periodic_BC(Er_next)
        # #self.residual.enforce_periodic_BC(F_next)

        # for b in range(self.N_quad):
        #      self.residual.enforce_periodic_BC(rho_next[b,:])
        # #t_3=t_2+0.5*dt
        # #------------------------------------------------------------------
        rho[:,:] = rho_next
        #Er[:]=Er_next
        #F[:]= F_next
        return rho, Er, F
    #------------------------------------------------------------------
    # Computes the projection matrix to the kernel of a matrix.
    # To be used to enforce conservation.
    #------------------------------------------------------------------
    # def Initialize_Projection_Matrix(self):
    #     Omega_inv=2.0*np.diag(1.0/self.omega)
    #     C    =np.zeros((2,self.N_quad))
    #     #----------------------------------------------------
    #     # Fill C
    #     #----------------------------------------------------
    #     C[0,:]=self.omega
    #     C[1,:]=self.omega*self.mu
    #     I     =np.eye(self.N_quad)
    #     #=----------------------------------------------------
    #     self.Projec_Matrix=I-Omega_inv @ (C.T @ ((np.linalg.inv(C @ Omega_inv @ C.T))@ C))
    #------------------------------------------------------------------
    # Projects to the kernel of a matrix to be used to enforce 
    # conservation.
    # #------------------------------------------------------------------
    # def Project_to_Kernel(self,vec):
    #     return self.Projec_Matrix @ vec
    # #------------------------------------------------------------------
    # def Correct_residual_rho(self,Res_rho):
    #     #------------------------------------------------------------------
    #     # Correct residual rho to enforce conservation
    #     #------------------------------------------------------------------
    #     Corrected_Res_rho=np.zeros((self.N_quad,(self.N_x+2*self.mesh.Ng)*(self.k+1)))
    #     for i in self.mesh.range_internal_x:
    #         for p in range(self.k+1):
    #             index=i*(self.k+1)+p
    #             Corrected_Res_rho[:,index]=self.Projec_Matrix @ Res_rho[:,index]
    #     return Corrected_Res_rho

    
    




