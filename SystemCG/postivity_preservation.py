from firedrake import *

"JUst in case I need to apply it in the future"
eps = 1e-14           # positivity tolerance (choose per-problem)
V = FunctionSpace(mesh, "DG", p)   # p = DG degree
u = Function(V)       # your DG solution (e.g. E_r)
# ... evolve u with DG + RK ...

# positivity limiter function
def zhang_shu_positivity_limiter(u, eps=1e-14):
    mesh = u.function_space().mesh()
    V = u.function_space()

    # 1) cell average (DG0 projection)
    DG0 = FunctionSpace(mesh, "DG", 0)
    u_avg = project(u, DG0)   # Function on DG0: one value per local cell

    # 2) local data arrays (local to each MPI process)
    u_dat = u.dat.data[:]           # local flattened dof array
    uavg_dat = u_avg.dat.data[:]    # local cell average array

    # 3) mapping: for each local cell get its local DOFs
    cell_node_map = V.cell_node_map().values  # shape (ncells_local, n_dofs_per_cell)
    ncells_local = cell_node_map.shape[0]
    dofs_per_cell = cell_node_map.shape[1]

    # small safety: if DG0 projection produced tiny negative due to roundoff, clamp
    uavg_dat[uavg_dat < eps] = uavg_dat[uavg_dat < eps]  # keep as is; if avg <= eps, limiter will handle below

    # 4) loop cells and apply Zhang-Shu scaling
    for ci in range(ncells_local):
        cell_dofs = cell_node_map[ci]  # array of global/local dof indices for this cell (local numbering)
        cell_vals = u_dat[cell_dofs].copy()   # local polynomial coefficients / nodal values in that cell

        # find the minimum of u at the chosen points. 
        # Here we take the polynomial nodal values (cell_vals). That works for nodal bases.
        u_min = cell_vals.min()
        u_bar = uavg_dat[ci]   # cell average

        # If average is non-positive or near zero, you might want to enforce a stricter floor.
        if u_bar <= eps:
            # If cell average itself is non-positive, we cannot salvage positivity by scaling; set minimal positive constant
            # (alternative: use a fallback positivity fix / optimization-based correction)
            u_dat[cell_dofs] = max(u_bar, eps)
            continue

        if u_min < eps:
            denom = u_bar - u_min
            if denom <= 0:
                theta = 0.0
            else:
                theta = min(1.0, (u_bar - eps) / denom)
            # scale around the average to preserve average
            new_cell_vals = u_bar + theta * (cell_vals - u_bar)
            u_dat[cell_dofs] = new_cell_vals

    # 5) write back to function (already modified u_dat in place)
    u.dat.data[:] = u_dat

# Example use inside time integrator (after each RK stage)
# For SSP-RK(2) for instance:
# stage1: u1 = u + dt * RHS(u)
# limiter(u1)
# stage2: u2 = 0.5*(u + u1 + dt*RHS(u1))
# limiter(u2)
