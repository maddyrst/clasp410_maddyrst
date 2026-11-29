# Climate 410, Lab 5
# Maddy St. Charles

import numpy as np
from scipy.interpolate import interp1d
from scipy.interpolate import RegularGridInterpolator
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import pylab as plt

# 0-20km to Easting, 0-10km to Northing
dx = 1 # km
dy = 1 # km
x = np.arange(0, 20+dx, dx)
y = np.arange(0, 10+dy, dy)
nx = len(x)
ny = len(y)

# hydropotential array initialization
phi = np.zeros((ny, nx))

# data from the wells on the left boundary
y_left = (0, 3, 6, 8) # position on y axis
phi_left = (967, 985, 1000, 990) # hydropotential m2/s2
# data from the wells on the right boundary
y_right = (1, 4, 9) 
phi_right = (965, 995, 970)

# interpolate left and right
interp_left = interp1d(y_left, phi_left, kind='linear', fill_value="extrapolate")(y)
interp_right = interp1d(y_right, phi_right, kind='linear', fill_value="extrapolate")(y)

phi[:, 0] = interp_left
phi[:, -1] = interp_right

# interpolate top and bottom
x_endpoints = (0, 20)
phi_bottom_endpoints = (phi[0,0], phi[0, -1])
phi_bottom = interp1d(x_endpoints, phi_bottom_endpoints, kind='linear', fill_value="extrapolate")(x)
phi[0, :] = phi_bottom
phi_top_endpoints = (phi[-1,0], phi[-1, -1])
phi_top = interp1d(x_endpoints, phi_top_endpoints, kind='linear', fill_value="extrapolate")(x)
phi[-1, :] = phi_top

# create 2D grid with X and Y
(X,Y) = np.meshgrid(x, y)
# number of elements in x and y excluding boundary conditions
Nx, Ny = len(x)-2, len(y)-2

# create sparse matrices
Dx = sp.spdiags((np.ones(Nx), -2*np.ones(Nx), np.ones(Nx)), (-1, 0, 1), Nx, Nx) / dx**2
Dy = sp.spdiags((np.ones(Ny), -2*np.ones(Ny), np.ones(Ny)), (-1, 0, 1), Ny, Ny) / dy**2

# print(Dx.todense()) # this prints it in an actual matrix
# # this lets you see where you have nonzero values in the matrix!
# plt.spy(Dx)
# plt.show()
# # same thing in the y direction
# print(Dy.todense())
# plt.spy(Dy)
# plt.show()

# create array of values of forcing for each node
rhs_array = np.zeros((Ny,Nx)) # same as unknowns
# assign known values to the forcing
rhs_array[:,0] = interp_left[1:-1]/dx**2 # left boundary condition
rhs_array[:, Nx-1] = interp_right[1:-1]/dx**2 # right boundary condition
rhs_array[0,:] = rhs_array[0,:] + phi_bottom[1:-1]/dy**2 # bottom boundary condition
rhs_array[Ny-1,:] = rhs_array[Ny-1,:] + phi_top[1:-1]/dy**2 # top boundary condition
# stretch out grid into giant column vector using fortran
rhs_column = rhs_array.ravel(order='F')

# 2D laplacian operator, using kronecker products (sets 1D derivative matrix up to be turned into 2D)
Ix = sp.eye(Nx)
Iy = sp.eye(Ny) 
A = sp.kron(Ix, Dy) + sp.kron(Dx, Iy)

# solve Ax=b (A * phi_int = -rhs_column)
phi_int = spla.spsolve(A, -rhs_column)
phi[1:-1, 1:-1] = phi_int.reshape((Ny, Nx), order='F') # reshape and put back into phi

# calculate spatial gradients
dx_m = dx * 1000 # km to m
dy_m = dy * 1000
dphi_dy, dphi_dx = np.gradient(phi, dy_m, dx_m)

# use Darcy's law to find plume travel path
# darcy's law: q = -(K/g) * grad(phi)
g = 9.81 # m/s2

def plume(K, dt=1):
    '''
    Parameters
        K: an integer or float that represents the hydraulic conductivity in m/s
        dt: an integer or float that represents the time step in hours
    This function calculates how long (in days) it takes the dioxane plume to reach the municipial well
    zone along the bottom of the given boundary. Given a hydraulic conductivity value (K), the function
    uses Darcy's Law equation to calculate the path of the plume in both the x and y directions. Those 
    paths are used to find the plume's current position by multiplying them by the total amount of time
    so far 
    '''
    u = -(K/g) * dphi_dx
    v = -(K/g) * dphi_dy

    # 2D interpolators for velocity
    u_interp = RegularGridInterpolator((y*1000, x*1000), u, bounds_error=False, fill_value=None)
    v_interp = RegularGridInterpolator((y*1000, x*1000), v, bounds_error=False, fill_value=None)

    # start at origin: (1, 7) km
    x_position = 1*1000
    y_position = 7*1000

    dt_sec = dt*3600 # hours to seconds
    time_elapsed = 0.0
    x_path = [x_position/1000]
    y_path = [y_position/1000]

    # go forward in time until the plume reaches the bottom boundary
    while y_position > 0:
        vx = u_interp([[y_position, x_position]])[0]
        vy = v_interp([[y_position, x_position]])[0]

        x_position += vx * dt_sec
        y_position += vy * dt_sec
        time_elapsed += dt_sec

        x_path.append(x_position/1000)
        y_path.append(y_position/1000)

    days = time_elapsed / (3600 * 24)

    return  days, x_path, y_path

# they gave us a range for hydraulic conductivity, so try a couple values
days_slow, px_slow, py_slow = plume(0.05)
days_mid, px_mid, py_mid = plume(0.125)
days_fast, px_fast, py_fast = plume(0.2)

print(days_slow)
print(days_mid)
print(days_fast)

# plot a figure that shows contours, velocity, and the plume trajectory
# plt.figure(figsize=(10,5))
# # hydropotential contours
# contour = plt.contourf(X, Y, phi, levels=20, cmap='viridis')
# plt.colorbar(contour, label='Hydropotential (m2/s2)')
# # velocity vectors
# plt.quiver(X, Y, -(0.125/g)*dphi_dx, -(0.125/g)*dphi_dy, color='white')
# plt.plot(px_mid, py_mid, label='Dioxane Plume Path', color='hotpink')
# plt.plot(1, 7, 'y*', label='Spill Origin', color='darkorange')
# plt.plot([7,14], [0,0], 'k-', label='Municipal Well Zone', color='pink', linewidth=6)
# plt.plot(np.zeros_like(y_left), y_left, 'ro', clip_on=False, label='Observation Wells')
# plt.plot(np.full_like(y_right, 20), y_right, 'ro', clip_on=False)
# plt.xlabel('Easting (km)')
# plt.ylabel('Northing (km)')
# plt.title('Aquifer Hydropotential and the Dioxane Plume Trajectory')
# plt.legend()
# plt.tight_layout()
# plt.show()