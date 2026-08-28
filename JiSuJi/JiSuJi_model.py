import jax
import jax.numpy as np
import numpy as onp
import os



def read_info_dat(filename):
    values = []
    with open(filename, "r") as f:
        for line in f:
            if not line.strip() or line.strip().startswith("#"): 
                continue
            parts = line.split()
            values.append(float(parts[1]))  
    return np.array(values)

def simulate_spikes(tmax, h, spike_arrive, spike_end, tau3, tau4, tref, R):
    nspikes = spike_arrive.shape[0]  
    
    if nspikes == 1:
        dt = np.array([0.0])
    else:
        dt = np.diff(spike_arrive)
        dt = np.concatenate([np.array([0.0]), dt])


    nsteps = int(tmax / h) + 1

    t = np.arange(nsteps) * h
    k = np.zeros(nsteps)

    c_amp = np.zeros(nspikes)
    c_recover = np.zeros(nspikes)
    aa = np.ones(nspikes)

    c_amp = c_amp.at[0].set(1.0)
    c_recover = c_recover.at[0].set(0.0)
    aa = aa.at[0].set(1.0)

    for j in range(1, nspikes):
        if j == 0:
            c_amp[j] = 1.0
            c_recover[j] = 0.0
            aa[j] = 1.0
        else:
            c_amp = c_amp.at[j].set(aa[j-1]*(1.0 - np.exp(-dt[j] / tau3))) 
            c_recover = c_recover.at[j].set(np.maximum((dt[j] - tref) / tau4, 0.0)) 
        aa = aa.at[j].set(np.minimum(c_amp[j] + c_recover[j], 1.0))  
        

    for j in range(nspikes):
        k = k + R * aa[j] * ((t > spike_arrive[j]) & (t <= spike_end[j]))

    return t, k

def f_func(time, x1, x2, k, t_array, k1, k2, k0, T0, q):
    """
    Compute derivative for x1
    """
    time = onp.array(time, dtype=onp.float64)
    t_array = onp.array(t_array, dtype=onp.float64)
    k = onp.array(k, dtype=onp.float64)

    kk = onp.interp(time, t_array, k)
    return 2.0*(k1*x1**2 + k2)*x2 - 2.0*k1*T0*x1**2 + kk*q - k0*x1

def g_func(x1, x2, k1, k2, T0):
    """
    Compute derivative for x2
    """
    return k1*T0*x1**2 - (k1*x1**2 + k2)*x2

def m_func(x2, F, A, Fm, tau1, tau2, T0):
    """
    Compute derivative for force
    """
    return A*x2*(1 - F/Fm) - F/(tau1 + tau2/T0*x2)

def run_simulation_RK4(t, x1, x2, force, k, k1, k2, k0, T0, q, A, Fm, tau1, tau2, h):
    n = len(t)
    for i in range(n - 1):
        # RK4 steps
        f_k1 = f_func(t[i], x1[i], x2[i], k, t, k1, k2, k0, T0, q)
        g_k1 = g_func(x1[i], x2[i], k1, k2, T0)
        m_k1 = m_func(x2[i], force[i], A, Fm, tau1, tau2, T0)
        
        f_k2 = f_func(t[i]+h/2, x1[i]+h*f_k1/2, x2[i]+h*g_k1/2, k, t, k1, k2, k0, T0, q)
        g_k2 = g_func(x1[i]+h*f_k1/2, x2[i]+h*g_k1/2, k1, k2, T0)
        m_k2 = m_func(x2[i]+h*g_k1/2, force[i]+h*m_k1/2, A, Fm, tau1, tau2, T0)
        
        f_k3 = f_func(t[i]+h/2, x1[i]+h*f_k2/2, x2[i]+h*g_k2/2, k, t, k1, k2, k0, T0, q)
        g_k3 = g_func(x1[i]+h*f_k2/2, x2[i]+h*g_k2/2, k1, k2, T0)
        m_k3 = m_func(x2[i]+h*g_k2/2, force[i]+h*m_k2/2, A, Fm, tau1, tau2, T0)
        
        f_k4 = f_func(t[i]+h, x1[i]+h*f_k3, x2[i]+h*g_k3, k, t, k1, k2, k0, T0, q)
        g_k4 = g_func(x1[i]+h*f_k3, x2[i]+h*g_k3, k1, k2, T0)
        m_k4 = m_func(x2[i]+h*g_k3, force[i]+h*m_k3, A, Fm, tau1, tau2, T0)
        
        x1[i+1] = x1[i] + h/6.0 * (f_k1 + 2*f_k2 + 2*f_k3 + f_k4)
        x2[i+1] = x2[i] + h/6.0 * (g_k1 + 2*g_k2 + 2*g_k3 + g_k4)
        force[i+1] = force[i] + h/6.0 * (m_k1 + 2*m_k2 + 2*m_k3 + m_k4)

    return x1, x2, force

# def rhs(y, t, k_arr, t_arr, k1, k2, k0, T0, q, A, Fm, tau1, tau2):
#     x1, x2, F = y

#     kk = np.interp(t, t_arr, k_arr)     

#     f = 2.0*(k1*x1**2 + k2)*x2 - 2.0*k1*T0*x1**2 + kk*q - k0*x1    
#     g = k1*T0*x1**2 - (k1*x1**2 + k2)*x2   
#     m = A*x2*(1.0 - F/Fm) - F/(tau1 + tau2/T0*x2) 

#     return np.array([f, g, m])


def JisuJi(path, spike_input_file="spike_related_input.dat"):
    filepath = os.path.join(path, spike_input_file)
    a = read_info_dat(filepath)
    k1, k2, T0, A, Fm, tau1, tau2, tau3, tau4, pulse_width, R, k0, q, latent_period, tref, h, tmax= a[:17]
    tmin = 0.0

    filepath = os.path.join(path, "spike_timing.dat")
    spike_arrive_time = np.array(onp.loadtxt(filepath, ndmin=1))

    spike_arrive = spike_arrive_time + latent_period
    spike_end = spike_arrive + pulse_width


    t, k = simulate_spikes(tmax, h, spike_arrive, spike_end, tau3, tau4, tref, R)

    ntemp_input_spikes=int(tmax/h) +1
    x1 = onp.zeros(ntemp_input_spikes)
    x2 = onp.zeros(ntemp_input_spikes)
    force = onp.zeros(ntemp_input_spikes)
    x1, x2, force = run_simulation_RK4(t, x1, x2, force, k, k1, k2, k0, T0, q, A, Fm, tau1, tau2, h)

    # output for debug
    filepath = os.path.join(path, "alevel.dat")
    arrays = [t, force, k, x1, x2]
    data = onp.column_stack([onp.array(a) for a in arrays])
    onp.savetxt(filepath, data, fmt='%.6e', header=' variables="t","f_pre","k","x1","x2"')

    return t, force



def energy_density_fiber_reinforce(u_grad, params,  ex_info, element_id):
    C10 = params[0]
    D1 = params[1]
    k1 = params[2]
    k2 = params[3]
    dim =3


    x1_1 = ex_info[7:10]
    x2_1 = ex_info[10:13]
    fdir1  = x1_1 - x2_1
    norm = np.linalg.norm(fdir1)
    fdir = (fdir1 / norm)[:, None] 
   
    M = fdir @ fdir.T
    
    I = np.eye(dim)
    F = u_grad + I
    C = F.T @ F
    I3 = np.linalg.det(C)
    J4= fdir.T @ C @ fdir   
    J4_bar = I3**(-1./3.)*J4
    J = np.linalg.det(F)
    Jinv = J**(-2. / 3.)
    I1 = np.trace(F.T @ F)
    energy_density = C10 * (Jinv * I1 - 3.) + 1./D1 * (J - 1.)**2.   + k1/k2/2.*(np.exp(k2*(J4_bar-1.)*(J4_bar-1.))-1.)
    energy_density = energy_density[0,0]
    return energy_density

def mat_3d_fiber_reinforce(u_grad, params, ex_info, element_id, cell_sol_flat):
    energy_fn = lambda u: energy_density_fiber_reinforce(u, params,  ex_info, element_id)
    stress = jax.grad(energy_fn)(u_grad)
    return stress



def mat_3d_fiber_reinforce_active(u_grad, params, ex_info, element_id, cell_sol_flat):

    energy_fn = lambda u: energy_density_fiber_reinforce(u, params, ex_info, element_id)
    stress = jax.grad(energy_fn)(u_grad)  
    
    dim =3
    I = np.eye(dim)
    F = u_grad + I

    x1_0 = ex_info[1:4]
    x2_0 = ex_info[4:7]
    x1_1 = ex_info[7:10]
    x2_1 = ex_info[10:13]

    L_ref = np.linalg.norm(x2_0 - x1_0)
    L_current = np.linalg.norm(x2_1 - x1_1)
    current_strain = L_current / L_ref

    sigma2 = ex_info[14]
    # ex_info[15]: activation pre-interpolated once per timestep in gen_extra_info.
    # np.interp(t, alevel[:,0], alevel[:,1]) inside vmap created an (nel, T)
    # intermediate, causing O(nel * T) peak memory.
    current_sigma2 = ex_info[15]

    active_stress_magnitude = current_sigma2 * sigma2

    direction = x2_1 - x1_1
    fiber = direction / np.linalg.norm(direction)       
    fiber_tensor = np.outer(fiber, fiber)                
    active_stress_magnitude = active_stress_magnitude/current_strain  
    active_stress = active_stress_magnitude * fiber_tensor

    stress = stress + F @ active_stress 

    return stress 

