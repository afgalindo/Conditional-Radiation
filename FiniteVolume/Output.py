import os
import numpy as np
from Kinetic import Kinetic
from matplotlib import pyplot as plt

# This class has the functionality to post-process the 
# results of the kinetic class and compute errors 
# with the exact solutions. Plotting functionality it 
# is also included in this class.
class Output:
    def __init__(self, kinetic, exact_rho ,exact_Er, exact_F):
        self.kinetic       = kinetic
        self.Final_Time    = kinetic.Final_Time
        self.epsilon       = kinetic.epsilon
        self.exact_rho     = exact_rho
        self.exact_Er      = exact_Er    # Exact solution for the energy density.
        self.exact_F       = exact_F     # Exact solution fo the flux.
        self.rho           = kinetic.rho # Conditional distribution.
        self.Er            = kinetic.Er  # Energy density at the cell centers.
        self.F             = kinetic.F   # Flux at the faces of the cells.
        self.T             = kinetic.T   # Temperature at the cell centers.
        self.moments_rho   = kinetic.moments_rho # Moments of the conditional distribution \rho
        self.quadrature    = kinetic.quadrature  # quadrature class
        self.mu            = self.quadrature.mu
        self.mesh          = kinetic.mesh  # Mesh class
        self.z_cell        = self.mesh.z_cell
        self.z_face        = self.mesh.z_face
     
    def plot_data(self, filename="simulation_results.png", folder="Plots"):
        if not os.path.exists(folder):
            os.makedirs(folder)


        # Increase figure width for three subplots
        plt.figure(figsize=(18, 5))

        # 1. Energy Density Plot
        plt.subplot(1, 3, 1)
        plt.plot(self.z_cell, self.exact_Er(self.z_cell,self.Final_Time), 'b', label='Exact$E_r$')
        plt.plot(self.z_cell, self.Er, 'r--', label='Approx $E_r$')
        plt.title('Energy Density ($E_r$)')
        plt.xlabel('z')
        plt.ylabel('$E_r$')
        plt.grid(True)
        plt.legend()

        # 2. Flux Plot
        plt.subplot(1, 3, 2)
        plt.plot(self.z_face, self.exact_F(self.z_face,self.Final_Time), label='Approx $F$')
        plt.plot(self.z_face, self.F, 'g--', label='Approx $F$')
        plt.title('Flux ($F$)')
        plt.xlabel('z')
        plt.ylabel('$F$')
        plt.grid(True)
        plt.legend()

        # 3. Temperature Plot
        plt.subplot(1, 3, 3)
        plt.plot(self.z_cell, self.T, 'b-', label='Approx $T$')
        plt.title('Temperature ($T$)')
        plt.xlabel('z')
        plt.ylabel('$T$')
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        save_path = os.path.join(folder, filename)
        plt.savefig(save_path, dpi=300)
        print(f"Plot saved to: {save_path}")
        plt.show()
    
    def plot_temperature(self, filename="temperature_profile.png", folder="Plots"):
        """Generates a standalone plot of the material temperature."""
        if not os.path.exists(folder):
            os.makedirs(folder)

   

        plt.figure(figsize=(8, 6))
        plt.plot(self.z_cell, self.T, 'b-', linewidth=2, label='Approx $T$')
        
        plt.title(f'Material Temperature Profile at $t = {self.Final_Time}$')
        plt.xlabel('Position ($z$)')
        plt.ylabel('Temperature ($T$)')
        plt.grid(True, which='both', linestyle='--', alpha=0.7)
        plt.legend()
        
        # Ensure the y-axis shows the full range from background to incoming
        plt.ylim(bottom=0) 

        save_path = os.path.join(folder, filename)
        plt.savefig(save_path, dpi=300)
        print(f"Temperature plot saved to: {save_path}")
        plt.show()

    def temperature_plot_test(self, filename="temperature_plot.png", folder="Plots", data_folder="Data"):
        # Create the directory if it doesn't exist
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"Directory '{folder}' created.")

        # File names provided
        # Er_filenames = [
        #     "Er_time_0_0.dat", "Er_time_0_1.dat", "Er_time_0_25.dat", 
        #     "Er_time_0_5.dat", "Er_time_0_75.dat", "Er_time_1_0.dat", 
        #     "Er_time_1_5.dat", "Er_time_2_0.dat"
        # ]

        plt.figure(figsize=(10, 6))

        # Read data from files and plot
        #for f_name in Er_filenames:
        #    file_path = os.path.join(data_folder, f_name)
            
        #    # Check if file exists to avoid crashing if a specific timestep is missing
        #    if os.path.exists(file_path):
                # Load data: Column 0 is z, Column 1 is Er
        #        data = np.loadtxt(file_path)
        #        z = data[:, 0]
        #        er_val = data[:, 1]**(1.0/4.0)  # Plotting Er^(1/4) for better visualization of temperature evolution

        #        # Convert filename time (0_25) to display time (0.25) for the legend
        #        display_time = f_name.split("time_")[1].replace(".dat", "").replace("_", ".")
                
        #        plt.plot(z, er_val, '--',label=f"t = {display_time}")
        #    else:
        #        print(f"Warning: {f_name} not found in {data_folder}. Skipping.")
        z = self.z_cell
        plt.plot(z, self.Er**(0.25),'g',label="Er^(1/4)")
        plt.plot(z, np.ones_like(z), 'k-', label='T=1.0')  # Initial condition line for reference
        # Formatting the plot
        plt.title('Evolution of Radiation Energy Density ($E_r^{1/4}$)')
        plt.xlabel('Space ($z$)')
        plt.ylabel('$E_r^{1/4}$')
        plt.legend(loc='upper right', ncol=2, fontsize='small')
        plt.grid(True, linestyle=':', alpha=0.7)
        
        plt.tight_layout()

        # Construct the full save path
        save_path = os.path.join(folder, filename)
        
        # Save the figure
        plt.savefig(save_path, dpi=300)
        print(f"Comparison plot successfully saved to: {save_path}")
        
        plt.show()

    def plot_rho_all_mu(self, filename="rho_distribution.png", folder="Plots"):
        """Plots all mu ordinates on a single plot to see the spread."""
        if not os.path.exists(folder):
            os.makedirs(folder)

        plt.figure(figsize=(10, 6))
        
        # Iterate through each quadrature point mu_m
        for m in range(len(self.mu)):
            # Extract interior rho for this specific mu
            rho_m       = self.rho[m, :]
            rho_m_ext   = self.exact_rho(self.z_cell,self.mu[m]/self.epsilon, self.Final_Time)
            label = f"$\mu = {self.mu[m]:.4f}$"
            plt.plot(self.z_cell, rho_m_ext, label= "exact")
            plt.plot(self.z_cell, rho_m, "--",label=label)

        plt.title(f'Conditional Distribution $\\rho(z, \mu)$ at $t = {self.Final_Time:.4f}$')
        plt.xlabel('Position ($z$)')
        plt.ylabel('$\\rho$')
        plt.grid(True, linestyle=':', alpha=0.6)
        
        # Place legend outside if there are many mu values
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small', ncol=1)
        
        plt.tight_layout()
        save_path = os.path.join(folder, filename)
        plt.savefig(save_path, dpi=300)
        print(f"Rho plot saved to: {save_path}")
        plt.show()

    def plot_rho_subplots(self, filename="rho_subplots.png", folder="Plots"):
        """Plots each mu in its own subplot for clearer individual viewing."""
        n_mu = len(self.mu)
        cols = 3
        rows = (n_mu + cols - 1) // cols

        plt.figure(figsize=(15, 4 * rows))
        
        for m in range(n_mu):
            plt.subplot(rows, cols, m + 1)
            #rho_m_ext   = self.exact_rho(self.z_cell,self.mu[m]/self.epsilon, self.Final_Time)
            #plt.plot(self.z_cell, rho_m_ext, color="magenta",label= "exact")
            plt.plot(self.z_cell, self.rho[m, :],"--", color='teal',label="approx")
            plt.title(f'$\mu = {self.mu[m]:.4f}$')
            plt.xlabel('z')
            plt.ylabel('$\\rho$')
            plt.grid(True, alpha=0.3)

        plt.suptitle(f'Spatial distribution of $\\rho$ for each $\mu$ at $t = {self.Final_Time:.4f}$', fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        if not os.path.exists(folder):
            os.makedirs(folder)
            
        save_path = os.path.join(folder, filename)
        plt.savefig(save_path)
        plt.show()
    
    def plot_moments_rho(self, filename="moments_rho.png", folder="Plots"):
        """Plots the 0th and 1st moments of the rho distribution."""
        if not os.path.exists(folder):
            os.makedirs(folder)

        # Extract moments for interior cells
        # moments_rho was initialized as (2, len(Er)) in Kinetic
        phi_approx = self.moments_rho[0,:]
        current_approx = self.moments_rho[1, :]
        
        
        plt.figure(figsize=(14, 6))

        # Subplot 1: 0th Moment vs Energy Density
        plt.subplot(1, 2, 1)
        plt.plot(self.z_cell, phi_approx, 'ro', markersize=4, alpha=0.6, label='$\phi = \int \\rho d\mu$')
        plt.plot(self.z_cell, np.ones_like(self.z_cell), 'k--', linewidth=1, label='Exact')
        plt.title(f'0th Moment (Scalar Flux) at $t={self.Final_Time}$')
        plt.xlabel('z')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.7)

        # Subplot 2: 1st Moment (Current)
        plt.subplot(1, 2, 2)
        plt.plot(self.z_cell, current_approx, 'g-', linewidth=2, label='$J = \int \mu \\rho d\mu$')
        plt.plot(self.z_cell, np.zeros_like(self.z_cell), 'k--', linewidth=1, label='Exact')
        
        plt.title(f'1st Moment (Current) at $t={self.Final_Time}$')
        plt.xlabel('z')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.7)

        plt.tight_layout()
        save_path = os.path.join(folder, filename)
        plt.savefig(save_path, dpi=300)
        print(f"Moments plot saved to: {save_path}")
        plt.show()
    
    def plot_error_rho(self, filename="error_rho_subplots.png", folder="Plots"):
        """Plots each mu in its errorown subplot for clearer individual viewing."""
        n_mu = len(self.mu)
        cols = 3
        rows = (n_mu + cols - 1) // cols

        plt.figure(figsize=(15, 4 * rows))
        
        for m in range(n_mu):
            plt.subplot(rows, cols, m + 1)
            rho_m_ext   = self.exact_rho(self.z_cell,self.mu[m]/self.epsilon, self.Final_Time)
            plt.plot(self.z_cell, rho_m_ext-self.rho[m,:], '--',color="magenta",label= "error")
            plt.title(f'$\mu = {self.mu[m]:.4f}$')
            plt.xlabel('z')
            plt.ylabel('$\\rho$')
            plt.grid(True, alpha=0.3)

        plt.suptitle(f'Spatial distribution of $\\rho$ for each $\mu$ at $t = {self.Final_Time:.4f}$', fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        if not os.path.exists(folder):
            os.makedirs(folder)
            
        save_path = os.path.join(folder, filename)
        plt.savefig(save_path)
        plt.show()

    def compute_errors(self):
        " Computes the L^{\infinity} errors of the approximation"
        N = self.quadrature.N_mu
        error_rho = np.zeros(N)
        #------------------------------
        for m in range(N):
            rho_m_ext   = self.exact_rho(self.z_cell,self.mu[m]/self.epsilon, self.Final_Time)
            local_error_rho= np.abs(rho_m_ext-self.rho[m,:])
            error_rho[m] = self.kinetic.staggered_fv.L2_norm_center(local_error_rho)

        Er_exact = self.exact_Er(self.z_cell, self.Final_Time)
        local_Er = np.abs(Er_exact-self.Er)
        error_Er = np.max(local_Er)#self.kinetic.staggered_fv.L2_norm_center(local_Er)

        F_exact  = self.exact_F(self.z_face, self.Final_Time)
        local_F  = np.abs(F_exact-self.F)
        error_F  = np.max(local_F)

        return error_rho, error_Er, error_F   
    
    def plot_data_moments(self, filename="simulation_results.png", folder="Plots"):
        if not os.path.exists(folder):
            os.makedirs(folder)


        # Increase figure width for three subplots
        plt.figure(figsize=(18, 5))

        # 1. Energy Density Plot
        plt.subplot(1, 3, 1)
        plt.plot(self.z_cell, self.Er, 'r--', label='Approx $E_r$')
        plt.title('Energy Density ($E_r$)')
        plt.xlabel('z')
        plt.ylabel('$E_r$')
        plt.grid(True)
        plt.legend()

        # 2. Flux Plot
        plt.subplot(1, 3, 2)
        plt.plot(self.z_face, self.F, 'g--', label='Approx $F$')
        plt.title('Flux ($F$)')
        plt.xlabel('z')
        plt.ylabel('$F$')
        plt.grid(True)
        plt.legend()

        # 3. Temperature Plot
        plt.subplot(1, 3, 3)
        plt.plot(self.z_cell, self.T, 'b-', label='Approx $T$')
        plt.title('Temperature ($T$)')
        plt.xlabel('z')
        plt.ylabel('$T$')
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        save_path = os.path.join(folder, filename)
        plt.savefig(save_path, dpi=300)
        print(f"Plot saved to: {save_path}")
        plt.show()

       