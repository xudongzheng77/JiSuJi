import jax
import jax.numpy as np



def mat_3d_linear(u_grad, params):
    E =  params[0]
    nu = params[1]
    mu = E/(2.*(1.+nu))
    lmbda = E*nu/((1.+nu)*(1.-2.*nu))
    epsilon = 0.5 * (u_grad + u_grad.T)    
    sigma = lmbda * np.trace(epsilon) * np.eye(3) + 2.*mu*epsilon 
    return sigma

def energy_density_3d_neo_hookean(u_grad, params):
    dim =3
    C10 = params[0]
    D1 = params[1]

    F = u_grad + np.eye(dim)
    I1 = np.trace(F.T @ F)
    J = np.linalg.det(F)
    Jinv = J**(-2. / 3.)
    energy_density = C10 * (Jinv * I1 - 3.) + 1./D1 * (J - 1.)**2. 
    return energy_density

def mat_3d_neo_hookean(u_grad, params):
    energy_fn = lambda u: energy_density_3d_neo_hookean(u, params)
    stress = jax.grad(energy_fn)(u_grad)
    return stress
