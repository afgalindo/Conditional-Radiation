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
    def __init__(self,kinetic,chaos,basis,mesh,exact_datum,Final_Time):
        #DG objects
        self.kinetic=kinetic                    #Stochastic Galerkin solver.
        self.basis=basis                        #basis function.
        self.mesh=mesh                          #mesh class
        self.N_x=self.mesh.N_x                  #Number of elements in the physical space x.
        self.k=self.basis.degree                #Degree of piecewise polynomial degree basis.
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
        self.output_file(Er_coeff,lim_x=10,'er.txt')
        self.output_file(F_coeff,lim_x=10, 'f.txt')
        
        self.plot_from_files('er.txt','f.txt')

    def output_file(self,coeff,lim_x,filename): # take in list of coefficients U
        points_x = np.linspace(-1.0,1.0,lim_x) #points where we are evaluating in each cell in x.
        
        # Check if the file already exists and delete it
        if os.path.isfile(filename):
            os.remove(filename)
            print("deleted")
        
        if os.path.isfile(filename_two):
            os.remove(filename_two)
            print("deleted")
        
        if os.path.isfile(filename_three):
            os.remove(filename_three)
            print("deleted")
        # Open a file to write the output
        with open(filename, 'w') as f:

            for i in range(self.mesh.N_x):
                for kx in range(lim_x):
                    xx=self.mesh.x[i] + 0.5*self.mesh.dx*points_x[kx] #Compute x coordinate
                    for y in points_y:
                        value=0.0
                        q=np.zeros((self.N_Chaos+1))
                        v=np.zeros((self.N_Chaos+1))
                        for k in range(self.N_Chaos):
                            q[k]=self.evaluate(chaos_coeff[k][i],points_x[kx])
                            
                        


                        # Write xx,S y, and value to the file
                        #error=value
                        #error=value
                        error=self.exact_solution(xx,y,self.Final_Time)-value
                        f.write(f"{xx}{error}\n")
        
        with open(filename_two, 'w') as f:
            #xx=np.pi
            #i=50        
            norm_xx_cut=2.0*(xx_cut-self.mesh.x[i_cut])/self.mesh.dx
            for y in points_y:
                value=0.0
                q=np.zeros((self.N_Chaos+1))
                v=np.zeros((self.N_Chaos+1))
                for k in range(self.N_Chaos):
                    q[k]=self.evaluate(chaos_coeff[k][i_cut],norm_xx_cut)
                            
                v=np.dot(self.S,q)
                
                for k in range(self.N_Chaos+1):
                    value+=v[k]*self.chaos.chaos_basis_element(k, y)

                # Write xx, y, and value to the file
                #error=value
                #error=self.exact_solution(xx_cut,y,self.T)
                error=self.exact_solution(xx_cut,y,self.T)-value
                f.write(f" {y} {error}\n")

        # Open a file to write the output
        with open(filename_three, 'w') as f:
            
            #y=0.5
            for i in range(self.mesh.N_x):
                for kx in range(lim_x):
                    xx=self.mesh.x[i] + 0.5*self.mesh.dx*points_x[kx] #Compute x coordinate
                    value=0.0
                    q=np.zeros((self.N_Chaos+1))
                    v=np.zeros((self.N_Chaos+1))
                    for k in range(self.N_Chaos):
                        q[k]=self.evaluate(chaos_coeff[k][i],points_x[kx])
                        v=np.dot(self.S,q)

                    for k in range(self.N_Chaos+1):
                        value+=v[k]*self.chaos.chaos_basis_element(k, yy_cut)

                    # Write xx, y, and value to the file
                    error=self.exact_solution(xx,yy_cut,self.T)-value
                    #error=value
                    #error=self.exact_solution(xx,yy_cut,self.T)
                    f.write(f"{xx} {error}\n")

    def plot_from_file(self,xx_cut,yy_cut):
        # Define the filename
        filename = 'approx_surface.txt'
        filename_two= f'bpp_cut_fixed_x_{xx_cut}.txt'
        filename_three=f'bpp_cut_fixed_y_{yy_cut}.txt'
        # Load data directly into NumPy arrays
        data = np.loadtxt(filename)
        Xp2, Yp2, Zp2 = data[:, 0], data[:, 1], data[:, 2]

        # Create a triangulation object
        tri = mtri.Triangulation(Xp2, Yp2)

        # Create the figure and 3D axes
        fig = plt.figure(figsize=(16, 9))
        ax = plt.axes(projection='3d')

        # Create the triangular surface plot
        trisurf = ax.plot_trisurf(Xp2, Yp2, Zp2, triangles=tri.triangles, cmap=plt.cm.jet, antialiased=True)

        # Add a color bar 
        colorbar = fig.colorbar(trisurf, ax=ax, shrink=0.5, aspect=5)
        colorbar.ax.tick_params(labelsize=14)  # Set the font size of the color bar

        # Adding axis labels
        ax.set_xlabel('X', fontweight='bold')
        ax.set_ylabel('Y', fontweight='bold')  # Changed from 'V' to 'Y' for consistency
        ax.set_zlabel('Error', fontweight='bold')

        # Add text with the values of self.N_x, self.dgr, and self.N
        ax.text2D(0.05, 0.95, f'N_x: {self.N_x}, dgr: {self.k}, N: {self.N_Chaos}', transform=ax.transAxes, fontsize=12, fontweight='bold', color='black')   
        # Show or save the plot
        plt.savefig('approx_surface.png')  # Uncomment if you want to save the figure
        #plt.show()


        T, Y = [], []
        for line in open(filename_two, 'r'):
            values = [float(s) for s in line.split()]
            T.append(values[0])
            Y.append(values[1])

        plt.figure(figsize=(8,8))
        plt.plot(T, Y)
         # Add text to the plot with yy_cut, N_x, dgr, and N values
        text_str = (f'xx_cut: {xx_cut}\n'
                    f'N_x: {self.N_x}\n'
                    f'degree: {self.k}\n'
                    f'N: {self.N_Chaos}')
    
        plt.text(0.05, 0.95, text_str, transform=plt.gca().transAxes,
             fontsize=12, fontweight='bold', color='black', verticalalignment='top')
        plt.savefig(f'bpp_cut_fixed_x_{xx_cut}.png')

        T, Y = [], []
        for line in open(filename_three, 'r'):
            values = [float(s) for s in line.split()]
            T.append(values[0])
            Y.append(values[1])

        plt.figure(figsize=(8,8))
        plt.plot(T, Y)
        # Add text to the plot with yy_cut, N_x, dgr, and N values
        text_str = (f'yy_cut: {yy_cut}\n'
                    f'N_x: {self.N_x}\n'
                    f'degree: {self.k}\n'
                    f'N: {self.N_Chaos}')
        plt.text(0.05, 0.95, text_str, transform=plt.gca().transAxes,
             fontsize=12, fontweight='bold', color='black', verticalalignment='top')
        plt.savefig(f'bpp_cut_fixed_y_{yy_cut}.png')



    #######################################################
    # This function will output the chaos coefficients    #
    # in different files.                                 #
    #######################################################
    def output_coefficients(self,chaos_coeff):
        # Loop to create new files with names based on the loop iteration
        for i in range(self.N_Chaos+1):
            # Create a filename based on the loop iteration
            filename = f"chaos_coeff_{i}.txt"
            # Check if the file already exists and delete it
            if os.path.isfile(filename):
                os.remove(filename)
                print("deleted")
            vectorized=self.vectorize_coeff(chaos_coeff[i])
            # Open the file in write mode and write some information 
            # Open a file and write the vector with each value on a new line
            with open(filename, "w") as file:
                for value in vectorized:
                    file.write(f"{value}\n")  

    #######################################################
    # This function will read the file produced in the    #
    # function above "output_coefficients" and reconstruct#
    # a coefficient, given a file .                       #
    # #####################################################
    def reconstruct_coeff(self,filename):    
        vectorized_coeff=np.zeros((self.basis.degree+1)*self.N_x) 
        coefficient=np.zeros((self.N_x,self.basis.degree+1))
        with open(filename, 'r') as file:
            # Read all lines and convert them to float, stripping any extra spaces
            vectorized_coeff = [float(line.strip()) for line in file]
            
        for i in range(self.N_x):
            for j in range(self.basis.degree+1):
                index=i*(self.basis.degree+1)+j
                coefficient[i][j]=vectorized_coeff[index]
        return coefficient
