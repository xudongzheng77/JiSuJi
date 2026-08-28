import sys
import os
import yaml
import meshio
import jax.numpy as np
from jax import lax

from JiSuJi.problem import Problem
from JiSuJi.solver import solver
from JiSuJi.generate_mesh import Mesh
from JiSuJi.utils_more import read_elsets, build_material_arrays
from JiSuJi.mats import (mat_3d_linear, mat_3d_neo_hookean,
                         mat_3d_user_defined, make_user_defined_energy)
from JiSuJi.JiSuJi_model import mat_3d_fiber_reinforce, mat_3d_fiber_reinforce_active
from JiSuJi.JiSuJi_model import JisuJi


MAT_REGISTRY = {
    'mat_3d_linear':                 lambda u, p, *_:                   mat_3d_linear(u, p),
    'mat_3d_neo_hookean':            lambda u, p, *_:                   mat_3d_neo_hookean(u, p),
    'mat_3d_fiber_reinforce':        lambda u, p, *args:                mat_3d_fiber_reinforce(u, p, *args),
    'mat_3d_fiber_reinforce_active': lambda u, p, ex, eid, sol:         mat_3d_fiber_reinforce_active(u, p, ex, eid, sol),
}


def build_model_fn(mat_cfg):
    """Return the 5-arg stress lambda for one YAML material entry.

    For 'user_defined', the energy-density expression in the YAML is compiled
    into an energy function and stress is obtained by automatic differentiation.
    """
    name = mat_cfg['model']
    if name == 'user_defined':
        expr = mat_cfg['energy_density']
        energy_density = make_user_defined_energy(expr)
        return lambda u, p, *_: mat_3d_user_defined(u, p, energy_density)
    return MAT_REGISTRY[name]


if len(sys.argv) < 2:
    print("Usage: python single_muscle_v10.py <input.yaml>")
    sys.exit(1)

with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)

geo = cfg['geometry']
els = cfg['element sets']
mats = cfg['materials']
bc  = cfg['boundary conditions']
out = cfg['outputs']
so  = cfg['solver']


mat_keys = [k for k in mats if isinstance(mats[k], dict)]
mat_names = [mats[k]['model'] for k in mat_keys]
models_cfg = [build_model_fn(mats[k]) for k in mat_keys]
mat_params = {k: mats[k]['params'] for k in mat_keys}
para_active = next((list(mats[k]['active_parameter'])
                    for k in mat_keys if 'active_parameter' in mats[k]), None)

# --- mesh ---
mesh_raw = meshio.read(geo['mesh_file'])
mesh = Mesh(mesh_raw.points, mesh_raw.cells_dict[geo['cell_type']])
nel = mesh.cells.shape[0]

# --- material ---
elset = read_elsets(els['element_set'])
material_ids, params_list = build_material_arrays(elset, mat_keys, mat_params, nel)

# --- activation ---
if 'JISUJI_related_inputs' in mats:
    t, single_fiber_force = JisuJi(mats['JISUJI_related_inputs'])
    max_stress, fiber_density = params_list[0, 7:9]
    alevel01_range = single_fiber_force / 1000.0 * fiber_density
    alevel = np.column_stack((t, alevel01_range))
else:
    alevel = None

# --- output directory ---
path_res = out['path_res']
if not os.path.exists(path_res):
    os.makedirs(path_res)

# --- loading nodes ---
nod_shape = mesh_raw.points.shape
loading_nodes_index = mesh_raw.point_sets[bc['node_set_loading']]
nod_loading = np.zeros(nod_shape[0], dtype=bool)
nod_loading = nod_loading.at[loading_nodes_index].set(True)

def loading(point, indx):
    return nod_loading[indx]


class LinearElasticity(Problem):
    def __init__(self, *args, material_ids=None, params_list=None,
                 para_active=None, alevel=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.material_ids = material_ids
        self.params_list = params_list
        self.para_active = para_active
        self.alevel = alevel

    def get_tensor_map(self):
        def stress(u_grad, element_id, extra_info, cell_sol_flat):
            material_id = self.material_ids[element_id]
            params = self.params_list[element_id]
            return lax.switch(material_id, models_cfg, u_grad, params,
                              extra_info, element_id, cell_sol_flat)
        return stress

    def get_surface_maps0(self):
        def surface_map(u, x):
            return np.array([0., 0., 0.])
        return [surface_map]


problem = LinearElasticity(
    mesh,
    vec=3,
    dim=3,
    ele_type=so['ele_type'],
    dirichlet_bc=1,
    bc_filename=bc['displacement_boundary_condition'],
    location_fns=[loading],
    density=so['density'],
    time_total=so['time_total'],
    time_dt=so['time_dt'],
    ndump=so['ndump'],
    material_ids=material_ids,
    params_list=params_list,
    alevel=alevel,
    para_active=para_active,
    dir_res=path_res,
    eta_s=so['eta_s'],
    eta_v=so['eta_v'],
)

f = open(out['debug_file'], "a")
sys.stdout = f
solver(problem, solver_options={'jax_solver': {}})
sys.stdout = sys.__stdout__
f.close()
