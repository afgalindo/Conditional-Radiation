import numpy as np
import math 
import os #Package to handle output 
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d import Axes3D  # Import Axes3D for 3D plotting
from Mesh import Mesh
from Basis import Basis
from Quadrature import Quadrature
from Kinetic import Kinetic


#This will produce output. For Plotting. Will receive the DG coeffcients
#of the chaos expansion coefficients. 
class Output:
    def __init__(self,kinetic,basis,mesh,exact_datum,Final_Time):
        #DG objects
        self.kinetic=kinetic                    #Stochastic Galerkin solver.
        self.basis=basis                        #basis function.
        self.mesh=mesh                          #mesh class
        self.N_x=self.mesh.N_x                  #Number of elements in the physical space x.
        self.k=self.basis.degree                #Degree of piecewise polynomial degree basis.
        #Mesh objects
        self.range_x=self.mesh.range_x          #Range of the mesh
        self.range_internal_x=self.mesh.range_internal_x #Range of the mesh
        #----------------
        # Exact solution
        #----------------
        #self.exact_rho = exact_datum[0]
        self.exact_Er  = exact_datum[1]
        self.exact_F   = exact_datum[2]
        #self.exact_T   = exact_datum[3]
        #-----------
        self.Final_Time = Final_Time
#Functions below for testing purpouses
    def evaluate(self, arr, xx): # this will calculate the summation of the (array * x^p) where degree p
        pol_sum = 0.0
        for p in range(self.basis.degree+1): # degree k
            pol_sum += arr[p] *self.basis.basis_at(p,xx)
        return pol_sum
#############################################################
#This will produce output for plotting purposes for now.    #
# chaos_coeff, is a list that contains the DG coefficients  #
# of the chaos expansion.                                   #
#############################################################
    def output_solution(self):
        Er_coeff = self.kinetic.Er
        F_coeff  = self.kinetic.F
        self.output_file(Er_coeff,'er.txt',lim_x=10)
        self.output_file(F_coeff,'f.txt',lim_x=10)
        
        self.plot_from_files('er.txt','f.txt')

    def output_file(self,coeff,filename,lim_x): # take in list of coefficients U
        points_x = np.linspace(-1.0,1.0,lim_x) #points where we are evaluating in each cell in x.
        
        # Check if the file already exists and delete it
        if os.path.isfile(filename):
            os.remove(filename)
            print("deleted")
        
        # Open a file to write the output
        with open(filename, 'w') as f:
            print(self.range_internal_x)
            for i in self.range_internal_x: # Loop over the elements
                # Extract the coefficients for evaluation
                eval_coeff=np.zeros(self.k + 1) #extracts the coefficients for evaluation.
                for l in range(self.k+1):
                        index=i*(self.k+1)+l
                        eval_coeff[l]=coeff[index]

                for kx in range(lim_x):
                    xx=self.mesh.x[i]+0.5*self.mesh.dx*points_x[kx] #Compute x coordinate
                    #Create array per-cell to evaluate
                    #index function is given by 
                    value=self.evaluate(eval_coeff,points_x[kx])
                    # Write xx,S y, and value to the file
                    f.write(f"{xx} {value}\n")

    #Plot from files.
    def plot_from_files(self,filename,filename_two):
        #Plots filename 1
        T, Y = [], []
        for line in open(filename, 'r'):
            values = [float(s) for s in line.split()]
            T.append(values[0])
            Y.append(values[1])
        
        plt.figure(figsize=(8,8))
        plt.plot(T, Y, label='Numerical solution')
        Y_exact=self.exact_Er(T,self.Final_Time)
        #Y_exact=[1.0]*len(T)
        plt.plot(T, Y_exact,label='Exact solution')
        plt.legend()
        plt.savefig(f'{filename}.png')
        #Plots filename 2
        T, Y = [], []
        for line in open(filename_two, 'r'):
            values = [float(s) for s in line.split()]
            T.append(values[0])
            Y.append(values[1])

        plt.figure(figsize=(8,8))
        plt.plot(T, Y, label='Numerical solution')
        Y_exact=self.exact_F(T,self.Final_Time)
        #Y_exact=[0.0]*len(T)
        plt.plot(T, Y_exact,label='Exact solution')
        plt.legend()
        plt.savefig(f'{filename_two}.png')