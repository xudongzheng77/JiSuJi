import jax.numpy as np
from jax import lax
import os
import meshio
import sys


from JiSuJi.problem import Problem
from JiSuJi.solver import solver
from JiSuJi.generate_mesh import Mesh

from JiSuJi.utils_more import read_el_mat
from JiSuJi.mats import mat_3d_linear
from JiSuJi.JiSuJi_model import mat_3d_fiber_reinforce_active
from JiSuJi.JiSuJi_model import JisuJi

mesh_raw = meshio.read("case_single_muscle/single_muscle_geo20k.inp")
cell_type='tetra'
mesh = Mesh(mesh_raw.points, mesh_raw.cells_dict[cell_type]) #
nel = mesh.cells.shape[0]

material_ids, params_list, para_active = read_el_mat("case_single_muscle/single_muscle_el_mat.inp", nel)


t, single_fiber_force = JisuJi("case_single_muscle")
max_stress, fiber_density = params_list[0, 7:9]
alevel01_range = single_fiber_force/1000.0 * fiber_density 
alevel = np.column_stack((t, alevel01_range))

path_res ='res/single_muscle_v10'
if not os.path.exists(path_res):
    os.makedirs(path_res)

class LinearElasticity(Problem):
    def __init__(self, *args, material_ids=None, params_list=None, para_active=None, alevel=None, **kwargs):
        super().__init__(*args, **kwargs)  
        
        self.material_ids = material_ids
        self.params_list = params_list
        self.para_active = para_active
        self.alevel = alevel
      
       
    def get_tensor_map(self):
        def stress(u_grad, element_id, extra_info, cell_sol_flat): 
            material_id = self.material_ids[element_id]
            params = self.params_list[element_id]
            ex_info = extra_info
            models = [
                lambda u, p, al, ex, eid, sol: mat_3d_linear(u, p),
                lambda u, p, al, ex, eid, sol: mat_3d_linear(u, p),
                lambda u, p, al, ex, eid, sol: mat_3d_fiber_reinforce_active(u, p, al,ex, eid, sol)
            ]
            return lax.switch(material_id, models, u_grad, params, alevel, ex_info, element_id, cell_sol_flat) 
        return stress

    def get_surface_maps0(self):    
        def surface_map(u, x):
            return np.array([0., 0., 0.])
        return [surface_map]
    

nod_shape = mesh_raw.points.shape
loading_nodes_index = mesh_raw.point_sets["nset_nx2"]
nod_loading=np.zeros(nod_shape[0], dtype=bool)
nod_loading=nod_loading.at[loading_nodes_index].set(True)

def loading(point,indx):
    return nod_loading[indx]
location_fns = [loading]



ele_type = 'TET4'

problem = LinearElasticity(mesh,
                           vec=3,
                           dim=3,
                           ele_type=ele_type,
                           dirichlet_bc =1,     
                           bc_filename = 'case_single_muscle/single_muscle_bc_v10.inp',
                           location_fns=location_fns,
                           density= 1.,
                           time_total= 100.0,
                           time_dt= 0.05, 
                           ndump=10, 
                           material_ids=material_ids,      
                           params_list=params_list,
                           alevel = alevel,
                           para_active=para_active,    
                           dir_res = path_res,
                           eta_s = 0.1,
                           eta_v= 0.1)

f = open("debug.txt", "a")   # --------
sys.stdout = f

solver(problem, solver_options={'jax_solver': {}})

sys.stdout = sys.__stdout__ 
f.close()

