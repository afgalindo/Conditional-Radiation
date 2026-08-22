import os
import numpy as np
from Kinetic import Kinetic
from matplotlib import pyplot as plt

# This class has the functionality to post-process the 
# results of the kinetic class and compute errors 
# with the exact solutions. Plotting functionality it 
# is also included in this class.
class Output:
    def __init__(self, kinetic):
        self.kinetic       = kinetic
        self.Final_Time    = kinetic.Final_Time
        self.epsilon       = kinetic.epsilon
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
