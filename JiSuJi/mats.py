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


def make_user_defined_energy(expr):
    """Build an energy-density function from a user-supplied expression string.

    The expression is written in terms of `u_grad` and `params` (exactly like
    energy_density_3d_neo_hookean), and may use `np` (jax.numpy). For example:

        params[0]*(J**(-2./3.)*I1 - 3.) + 1./params[1]*(J - 1.)**2.

    The following convenience names are available in the expression in addition
    to `u_grad`, `params`, and `np`:
        F  = u_grad + I        (deformation gradient)
        C  = F.T @ F           (right Cauchy-Green tensor)
        J  = det(F)
        I1 = trace(F.T @ F)
        I2 = 0.5*(I1**2 - trace(C @ C))
        I3 = det(C)
    """
    code = compile(expr, "<user_defined_energy>", "eval")

    def energy_density(u_grad, params):
        dim = 3
        I = np.eye(dim)
        F = u_grad + I
        C = F.T @ F
        J = np.linalg.det(F)
        I1 = np.trace(C)
        I2 = 0.5 * (I1 ** 2 - np.trace(C @ C))
        I3 = np.linalg.det(C)
        env = {"np": np, "jax": jax, "u_grad": u_grad, "params": params,
               "F": F, "C": C, "I": I, "J": J, "I1": I1, "I2": I2, "I3": I3}
        return eval(code, {"__builtins__": {}}, env)

    return energy_density


def mat_3d_user_defined(u_grad, params, energy_density):
    """Stress for a user-defined energy density, via automatic differentiation."""
    energy_fn = lambda u: energy_density(u, params)
    stress = jax.grad(energy_fn)(u_grad)
    return stress
