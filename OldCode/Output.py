import numpy as np
import math 
import os #Package to handle output 
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d import Axes3D  # Import Axes3D for 3D plotting
from Mesh import Mesh
from Basis import Basis
from GLobatto_Quadrature import GLobatto_Quadrature
from GLegendre_Quadrature import GLegendre_Quadrature
#from Kinetic import Kinetic


#This will produce output. For Plotting. Will receive the DG coeffcients
#of the chaos expansion coefficients. 
class Output:
    #def __init__(self,basis,mesh,quadrature_in_x,gauss_point,exact_datum,Final_Time):
    def __init__(self,kinetic,basis,mesh,quadrature_in_x,quadrature_in_mu,gauss_point,exact_datum,Final_Time):
        #DG objects
        self.kinetic=kinetic                     #Kinetic equation solver.
        self.basis=basis                         #basis function.
        self.mesh=mesh                           #mesh class
        self.quadrature_in_x=quadrature_in_x     #quadrature class for physical space x..
        self.quadrature_in_mu=quadrature_in_mu #quadrature class for phase space mu.
        #Physical space variables
        self.N_x=self.mesh.N_x                   #Number of elements in the physical space x.
        self.nBas=self.basis.N_quad               #Number of Nodal points in the Nodal DG basis.
        self.b=gauss_point                      #Gauss points in physical space.
        #Mesh objects
        self.range_x=self.mesh.range_x          #Range of the mesh
        self.range_internal_x=self.mesh.range_internal_x #Range of the mesh
        #Quadrature in phase space variables
        self.N_quad=self.quadrature_in_mu.N_quad          #Number of quadrature points in phase space.
        self.mu, self.omega=self.quadrature_in_mu.return_quadrature() #Quadrature points and weights in phase space.
        #----------------
        # Exact solution
        #----------------
        self.exact_rho = exact_datum[0]
        self.exact_Er  = exact_datum[1]
        self.exact_F   = exact_datum[2]
        #self.exact_T   = exact_datum[3]
        #-----------
        self.Final_Time = Final_Time
        #-----------
#############################################################
#This will produce output for plotting purposes for now.    #
# chaos_coeff, is a list that contains the DG coefficients  #
# of the chaos expansion.                                   #
#############################################################
    def Exact_rho_at(self,zz,t):
        return self.exact_rho(zz,self.mu[self.b],t) #Exact rho at the point xx and time t.
        
    # def exact_energy(self,z,t): #Exact energy
    #      z=np.array(z) #Transform z to an array.
    #      return np.ones_like(z)
    
    # def exact_momentum(self, z, t):  # Exact momentum
    #     z = np.array(z)  # Transform z to an array.
    #     return np.zeros_like(z)  # Exact momentum is zero.
    
    def output_solution(self):
        rho_coeff = self.kinetic.rho
        Er_coeff = self.kinetic.Er
        F_coeff  = self.kinetic.F

        #energy_coeff = self.kinetic.energy
        #momentum_coeff = self.kinetic.momentum
        #----------------
        # Creates output files
        #----------------
        self.output_file(rho_coeff[self.b,:],'rho.txt',lim_x=10)
        #self.output_file(Er_coeff,'er.txt',lim_x=10)
        #self.output_file(F_coeff,'f.txt',lim_x=10)
        #self.output_file(energy_coeff,'energy.txt',lim_x=10)
        #self.output_file(momentum_coeff,'momentum.txt',lim_x=10)   
        #----------------
        # Plotting
        #----------------
        self.plot_from_file('rho.txt',self.Exact_rho_at)
        #self.plot_from_file('er.txt',self.exact_Er)
        #self.plot_from_file('f.txt',self.exact_F)
        #self.plot_from_file('energy.txt',self.exact_energy)
        #self.plot_from_file('momentum.txt',self.exact_momentum)

    def output_file(self,coeff,filename,lim_x): # take in list of coefficients U
        points_x = np.linspace(-0.5,0.5,lim_x) #points where we are evaluating in each cell in x.
        
        # Check if the file already exists and delete it
        if os.path.isfile(filename):
            os.remove(filename)
            print("deleted")
        
        # Open a file to write the output
        with open(filename, 'w') as f:
            for i in self.range_internal_x: # Loop over the elements
                # Extract the coefficients for evaluation
                eval_coeff=coeff[i*self.nBas:(i+1)*self.nBas]

                for kx in range(lim_x):
                    xx=self.mesh.x[i]+self.mesh.dx*points_x[kx] #Compute x coordinate
                    #index function is given by 
                    value=self.basis.evaluate(eval_coeff,points_x[kx])
                    # Write xx,S y, and value to the file
                    f.write(f"{xx} {value}\n")
        

    #Plot from files.
    def plot_from_file(self, filename, exact_solution):
        # Plot filename 1
        T, Y = [], []
        for line in open(filename, 'r'):
            values = [float(s) for s in line.split()]
            T.append(values[0])
            Y.append(values[1])
        
        plt.figure(figsize=(8, 8))
        plt.plot(T, Y, label='Numerical solution'f' {filename}')
        Y_exact = exact_solution(T, self.Final_Time)
        plt.plot(T, Y_exact, label='Exact solution',linestyle='--')
        plt.legend()
        plt.savefig(f'{filename}.png')
        
        