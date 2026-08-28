import jax
import jax.numpy as np
import numpy as onp
import re
import os
import sys        
import scipy
from JiSuJi import logger


def rk4_step(f, y, t, dt, *args):
    k1 = f(t, y, *args)
    k2 = f(t + dt/2, y + dt*k1/2, *args)
    k3 = f(t + dt/2, y + dt*k2/2, *args)
    k4 = f(t + dt,   y + dt*k3,   *args)
    return y + dt*(k1 + 2*k2 + 2*k3 + k4)/6

def ode_system(t, y, sigma_CE_t, t1, t2):
    sigma1, sigma2 = y

    ds1 = (sigma_CE_t - sigma1) / t1
    ds2 = (sigma1 - sigma2) / t2

    return np.array([ds1, ds2])


def read_with_includes(filepath):
    """Read a file, recursively expanding *include directives."""
    lines_out = []
    try:
        base_dir = os.path.dirname(os.path.abspath(sys.modules["__main__"].__file__))
    except AttributeError:
        # Happens if run in interactive mode (e.g., Jupyter)
        base_dir = os.getcwd()
    print('base= ',base_dir)

    # base_dir = os.path.dirname(os.path.abspath(__file__))

    with open(filepath, "r") as f:
        lines = f.readlines()

    for line in lines:
        stripped = line.strip()
        if stripped.lower().startswith("*include"):
            # Extract the filename
            match = re.search(r"input\s*=\s*([^\s,]+)", stripped, re.IGNORECASE)
            if not match:
                raise ValueError(f"Invalid *include syntax in line: {line}")
            include_name = match.group(1)
            include_path = os.path.join(base_dir, include_name)
            lines_out.extend(read_with_includes(include_path))
        else:
            lines_out.append(line)
    return lines_out

def remove_comments(lines):
    # remove empty lines or lines begin with **
    return [line for line in lines if not line.strip().startswith("**") and line.strip() != ""]


    
def read_el_mat(filename, nel):
    lines = read_with_includes(filename)
    lines = remove_comments(lines)


    elset = {}         
    mat_property = {}   
    para_active = None   
    i = 0
    elset_count = -1
    mat_count = -1

    while i < len(lines):
        line = lines[i].strip()

        # Case 1: *elset
        if line.lower().startswith("*elset"):
            elset_count += 1
            current_elset = []
            i += 1

            while i < len(lines) and not lines[i].strip().startswith("*"):
                nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", lines[i]) 
                current_elset.extend(map(int, nums))
                i += 1

            elset[elset_count] = onp.array(current_elset, dtype=int)
            continue

        # Case 2: *mat
        elif line.lower().startswith("*mat"):
            mat_count += 1
            current_mat = []

            i += 1
            while i < len(lines) and not lines[i].strip().startswith("*"):
                nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", lines[i])
                current_mat.extend(map(float, nums))
                i += 1

            mat_property[mat_count] = onp.array(current_mat, dtype=float)
            continue

        # Case 3: activeparameter
        elif line.lower().startswith("*activeparameter"):
            i += 1
            if i < len(lines):
                next_line = lines[i].strip()
                # if not (next_line.startswith("**") or next_line == ""):
                nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", next_line)
                para_active = list(map(float, nums))   # read in as list
            i += 1
            continue

        i += 1
    
    material_ids = np.zeros(nel, dtype=int)  
    param_len = max(len(v) for v in mat_property.values())
    params_list = np.zeros((nel, param_len), dtype=float)


    for mat_idx, els in elset.items():
        for e in els.astype(int):
            material_ids = material_ids.at[e - 1].set(mat_idx)
            params_list = params_list.at[e - 1, :len(mat_property[mat_idx])].set(mat_property[mat_idx])

    return material_ids, params_list, para_active


def read_elsets(filename):
    """Read the *elset blocks from an element-set file, keyed by elset name.

    The name is the token following the leading '*' (e.g. '*elset_el_x1'
    -> 'elset_el_x1'). Material parameters are not read here -- they come from
    the YAML and are matched to these names in build_material_arrays.
    """
    lines = read_with_includes(filename)
    lines = remove_comments(lines)

    elset = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.lower().startswith("*elset"):
            name = line[1:].strip()
            current_elset = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("*"):
                nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", lines[i])
                current_elset.extend(map(int, nums))
                i += 1
            elset[name] = onp.array(current_elset, dtype=int)
            continue
        i += 1
    return elset


def build_material_arrays(elset, mat_keys, mat_params, nel):
    """Map per-elset material parameters onto per-element arrays.

    elset      : dict {elset_name: element ids} from read_elsets.
    mat_keys   : ordered list of elset names; a name's position in this list
                 is the integer material id used by the solver's lax.switch.
    mat_params : dict {elset_name: 1D param sequence}.
    """
    missing = [k for k in mat_keys if k not in elset]
    if missing:
        raise KeyError(f"materials reference unknown element sets: {missing}; "
                       f"available in element_set file: {sorted(elset)}")

    material_ids = np.zeros(nel, dtype=int)
    param_len = max(len(p) for p in mat_params.values())
    params_list = np.zeros((nel, param_len), dtype=float)

    for mat_idx, name in enumerate(mat_keys):
        p = onp.asarray(mat_params[name], dtype=float)
        for e in elset[name].astype(int):
            material_ids = material_ids.at[e - 1].set(mat_idx)
            params_list = params_list.at[e - 1, :len(p)].set(p)

    return material_ids, params_list


def read_disp_bc(bc_filename):
    lines = read_with_includes(bc_filename)
    lines = remove_comments(lines)

    amplitude_dict = {} 
    disp_bc_info = []

    # -------------------------------
    # 1️⃣ Handle *AMPLITUDE block
    # -------------------------------
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        line_lower = line.lower()

        if line_lower.startswith("*amplitude"):
            # Extract name (case-insensitive)
            m = re.search(r"name\s*=\s*([^\s,]+)", line, flags=re.IGNORECASE)
            if not m:
                raise ValueError(f"Missing amplitude name in line: {line}")
            amp_name = m.group(1).strip()

            # Read data lines until next '*'
            amp_data = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("*"):
                parts = re.split(r"[,\s]+", lines[i].strip())
                if len(parts) >= 2:
                    amp_data.append([float(parts[0]), float(parts[1])])
                i += 1

            amplitude_dict[amp_name] = onp.array(amp_data, dtype=float)
            continue  # skip increment — already at next keyword
        i += 1

    # -------------------------------
    # 2️⃣ Handle *boundary block
    # -------------------------------
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        line_lower = line.lower()

        if line_lower.startswith("*boundary"):
            # Extract amplitude name (if any)
            m = re.search(r"amplitude\s*=\s*([^\s,]+)", line, flags=re.IGNORECASE)
            amp_name = m.group(1).strip() if m else None

            # Read load data until next '*'
            disp_bc_data = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("*"):
                parts = re.split(r"[,\s]+", lines[i].strip())
                # if len(parts) >= 3:
                disp_bc_data.append([int(parts[0])-1, int(parts[1])-1, float(parts[2])]) 
                i += 1

            # Find amplitude array by name if available
            amp_array = amplitude_dict.get(amp_name)
            disp_bc_info.append({
                "amp_name": amp_name,
                "disp_bc": onp.array(disp_bc_data),
                "amplitude": amp_array
            })
            continue
        i += 1

    disp_bc_whole = onp.vstack([item["disp_bc"] for item in disp_bc_info if item["disp_bc"].size > 0])

    return disp_bc_whole, disp_bc_info




def update_diagonal(A_scipy, dependent_dofs, ndim):
    cols = onp.setdiff1d(onp.arange(ndim)  , dependent_dofs)
    rows = cols
    vals = onp.ones_like(cols, dtype=int) 
    T_scipy_diagonal_of_nondep = scipy.sparse.csr_array((vals, (rows, cols)), shape=(ndim,ndim))
    A_scipy = A_scipy + T_scipy_diagonal_of_nondep

    return A_scipy

def compute_sigma_TV(normalized_strain_rate, sp):
    return jax.lax.cond(
        normalized_strain_rate <= 0,
        lambda nsr: 1 - (1 + sp) / (-sp + nsr) * nsr,
        lambda nsr: 1 + nsr * 0.4 * (1 + 0.5 * sp) / (0.5 * sp + nsr),
        operand=normalized_strain_rate
    )
def compute_t12(strain_rate):
    def true_fn(sr):
        val = -0.01911 / sr
        return val, val

    def false_fn(sr):
        return 2.0, 2.0

    return jax.lax.cond(
        strain_rate < -0.0001,
        true_fn, 
        false_fn,
        operand=strain_rate
    )
    
def gen_extra_info(nel, npt, problem, dofs, dofs_old0, sigma_old, current_sigma2_global):
    # The active fiber machinery below is only needed by
    # mat_3d_fiber_reinforce_active. When no material uses it, para_active is
    # None: return zeroed extra_info (unused by other materials) and pass the
    # sigma state through unchanged.
    if problem.para_active is None:
        return np.zeros((nel, 16), dtype=np.float64), sigma_old

    sf, m, optimal_length, sp, _, _, max_strain_rate = problem.para_active

    extra_info = np.zeros((nel, 16), dtype=np.float64)  # index 15: current_sigma2
    nmaterial = np.max(problem.material_ids)+1
    if len(problem.params_list[0])>=6:
        for i in range(nmaterial):
            irow = np.argmax(problem.material_ids == i)
            mask = problem.material_ids == i
            param = problem.params_list[irow]
            nn1, nn2 = int(param[4])-1, int(param[5])-1
            if nn1 < 0 or nn2 < 0 or nn1 > npt - 1 or nn2 > npt - 1:
                extra_info_row = np.zeros((1, 16), dtype=np.float64)
            else:
                sol_list = problem.unflatten_fn_sol_list(dofs)
                sol_old_list = problem.unflatten_fn_sol_list(dofs_old0)
                L0 = np.linalg.norm(problem.fes[0].mesh.points[nn1, :] - problem.fes[0].mesh.points[nn2, :])
                Lcurrent = np.linalg.norm(sol_list[0][nn1] + problem.fes[0].mesh.points[nn1, :] - sol_list[0][nn2] - problem.fes[0].mesh.points[nn2, :])
                Ltemp    = np.linalg.norm(sol_old_list[0][nn1] + problem.fes[0].mesh.points[nn1, :] - sol_old_list[0][nn2] - problem.fes[0].mesh.points[nn2, :])
                strain_rate = (Lcurrent- Ltemp)/L0/problem.time_dt

                normalized_strain_rate = strain_rate/max_strain_rate
                sigma_TV = compute_sigma_TV(normalized_strain_rate, sp)
                current_strain = Lcurrent / L0
                sigma_TL = np.exp(-((current_strain- optimal_length)/sf)**2) + m*current_strain
                sigma_CE_t = sigma_TL * sigma_TV
                t1, t2 = compute_t12(strain_rate)
                y_next = rk4_step(ode_system, sigma_old, problem.time_current, problem.time_dt, sigma_CE_t, t1, t2)


                extra_info_row = np.concatenate([
                    np.array([problem.time_current]),
                    problem.fes[0].mesh.points[nn1, :],
                    problem.fes[0].mesh.points[nn2, :],
                    sol_list[0][nn1] + problem.fes[0].mesh.points[nn1, :],
                    sol_list[0][nn2] + problem.fes[0].mesh.points[nn2, :],
                    np.array([strain_rate]),
                    np.array([y_next[1]]),
                    np.array([current_sigma2_global]),  # index 15
                ])
            extra_info = np.where(mask[:, None], extra_info_row, extra_info)
    return extra_info, y_next

def compute_me_matrix_tet4():
    """compute element mass matrix"""
    me = 2 * onp.eye(12)
    for i in range(12):
        for j in range(12):
            if (abs(i - j) % 3 == 0) and (i != j):
                me[i, j] = 1
    return me

   

def compute_volume_tet4(x,y,z):
    v_mat = onp.zeros((4, 4))
    v_mat[0] = 1
    v_mat[1] = x # x of the four nodes
    v_mat[2] = y # y of the four nodes
    v_mat[3] = z
    
    return abs(onp.linalg.det(v_mat))/6.0