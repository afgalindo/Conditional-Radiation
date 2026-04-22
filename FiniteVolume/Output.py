import os
import numpy as np
from Kinetic import Kinetic
from matplotlib import pyplot as plt

# This class has the functionality to post-process the 
# results of the kinetic class and compute errors 
# with the exact solutions. Plotting functionality it 
# is also included in this class.
class Output:
    def __init__(self, kinetic ,exact_Er, exact_F):
        self.kinetic       = kinetic
        self.Final_Time    = kinetic.Final_Time
        self.exact_Er      = exact_Er   # Exact solution for the energy density.
        self.exact_F       = exact_F    # Exact solution fo the flux.
        self.Er            = kinetic.Er # Energy density at the cell centers.
        self.F             = kinetic.F  # Flux at the faces of the cells.
        self.T             = kinetic.T  # Temperature at the cell centers.
        self.mesh          = kinetic.mesh
        self.idz_int_cell  = self.mesh.idz_int_cell
        self.idz_int_faces = self.mesh.idz_int_faces
        self.z_cell_int    = self.mesh.z_cell[self.idz_int_cell] # Interior cell values of the mesh. Used to plot Er
        self.z_face_int    = self.mesh.z_face[self.idz_int_faces] # Interior face values of the mesh. Used to plot Fa

    def plot_data(self, filename="simulation_results.png", folder="Plots"):
        if not os.path.exists(folder):
            os.makedirs(folder)

        # Extract interior data (excluding ghost cells)
        approx_Er_data = self.Er[self.mesh.idz_int_cell]
        approx_F_data  = self.F[self.mesh.idz_int_faces]
        approx_T_data  = self.T[self.mesh.idz_int_cell]  # Fixed: Reference T, not Er

        # Increase figure width for three subplots
        plt.figure(figsize=(18, 5))

        # 1. Energy Density Plot
        plt.subplot(1, 3, 1)
        plt.plot(self.z_cell_int, approx_Er_data, 'r-', label='Approx $E_r$')
        plt.title('Energy Density ($E_r$)')
        plt.xlabel('z')
        plt.ylabel('$E_r$')
        plt.grid(True)
        plt.legend()

        # 2. Flux Plot
        plt.subplot(1, 3, 2)
        plt.plot(self.z_face_int, approx_F_data, 'g-', label='Approx $F$')
        plt.title('Flux ($F$)')
        plt.xlabel('z')
        plt.ylabel('$F$')
        plt.grid(True)
        plt.legend()

        # 3. Temperature Plot
        plt.subplot(1, 3, 3)
        plt.plot(self.z_cell_int, approx_T_data, 'b-', label='Approx $T$')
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

        # Extract interior temperature data
        approx_T_data = self.T[self.mesh.idz_int_cell]

        plt.figure(figsize=(8, 6))
        plt.plot(self.z_cell_int, approx_T_data, 'b-', linewidth=2, label='Approx $T$')
        
        plt.title(f'Material Temperature Profile at $t = {self.Final_Time}$')
        plt.xlabel('Position ($z$)')
        plt.ylabel('Temperature ($T$)')
      #  plt.grid(True, which='both', linestyle='--', alpha=0.7)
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
        Er_filenames = [
            "Er_time_0_0.dat", "Er_time_0_1.dat", "Er_time_0_25.dat", 
            "Er_time_0_5.dat", "Er_time_0_75.dat", "Er_time_1_0.dat", 
            "Er_time_1_5.dat", "Er_time_2_0.dat"
        ]

        plt.figure(figsize=(10, 6))

        # Read data from files and plot
        for f_name in Er_filenames:
            file_path = os.path.join(data_folder, f_name)
            
            # Check if file exists to avoid crashing if a specific timestep is missing
            if os.path.exists(file_path):
                # Load data: Column 0 is z, Column 1 is Er
                data = np.loadtxt(file_path)
                z = data[:, 0]
                er_val = data[:, 1]**(1.0/4.0)  # Plotting Er^(1/4) for better visualization of temperature evolution

                # Convert filename time (0_25) to display time (0.25) for the legend
                display_time = f_name.split("time_")[1].replace(".dat", "").replace("_", ".")
                
                plt.plot(z, er_val, '--',label=f"t = {display_time}")
            else:
                print(f"Warning: {f_name} not found in {data_folder}. Skipping.")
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