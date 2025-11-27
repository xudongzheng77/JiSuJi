import numpy as onp
import jax
import jax.numpy as np
import jax.flatten_util
from dataclasses import dataclass
from typing import Any, Callable, Optional, List, Union
import functools

from JiSuJi.utils import timeit 
from JiSuJi.generate_mesh import Mesh
from JiSuJi.fe import FiniteElement
from JiSuJi import logger
from JiSuJi.utils_more import compute_me_matrix_tet4, compute_volume_tet4


@dataclass
class Problem:
    mesh: Mesh
    vec: int
    dim: int
    ele_type: str = 'HEX8'
    gauss_order: int = None
    dirichlet_bc_info: Optional[List[Union[List[Callable], List[int], List[Callable]]]] = None
    location_fns: Optional[List[Callable]] = None
    additional_info: Any = ()
    dirichlet_bc: int = 0
    bc_filename: str = 'bc.inp'
    problem_type: str = 'DYNAMIC'
    beta= 0.25
    gamma= 0.5
    eta_s: float= 0.0
    eta_v: float= 0.0
    density: float= 1000.
    time_total: float= 1.
    time_dt: float= 0.1
    time_current: float=0.
    ndump: int= 20
    f_cload: Any = None
    alevel: Any = None
    dir_res: Any = None
    T_mat_scipy: Any = None 
    dependent_dofs = onp.array([], dtype=int)   

    
    
    def __post_init__(self):

        if type(self.mesh) != type([]): 
            self.mesh = [self.mesh]
            self.vec = [self.vec]
            self.ele_type = [self.ele_type]
            self.gauss_order = [self.gauss_order]
            self.dirichlet_bc_info = [self.dirichlet_bc_info]

        self.num_vars = len(self.mesh) # =1
        
        self.fes = [FiniteElement(mesh=self.mesh[i], 
                                  vec=self.vec[i], 
                                  dim=self.dim, 
                                  ele_type=self.ele_type[i], 
                                  gauss_order=self.gauss_order[i] if type(self.gauss_order) == type([]) else self.gauss_order,
                                  dirichlet_bc = self.dirichlet_bc,
                                  bc_filename = self.bc_filename,
                                  dirichlet_bc_info=self.dirichlet_bc_info[i] if type(self.dirichlet_bc_info) == type([]) else self.dirichlet_bc_info,
                                )
                    for i in range(self.num_vars)] 
                                  
        
        self.cells_list = [fe.cells for fe in self.fes]
        self.num_cells = self.fes[0].num_cells
        self.boundary_inds_list = self.fes[0].get_boundary_conditions_inds(self.location_fns)
        self.f_cload = onp.zeros_like(self.fes[0].mesh.points)  

        self.offset = [0] 
        for i in range(len(self.fes) - 1):
            self.offset.append(self.offset[i] + self.fes[i].num_total_dofs)

        def find_ind(*x):
            inds = []
            for i in range(len(x)):
                x[i].reshape(-1)
                crt_ind = self.fes[i].vec * x[i][:, None] + np.arange(self.fes[i].vec)[None, :] + self.offset[i]
                inds.append(crt_ind.reshape(-1))

            return np.hstack(inds)
        

        inds = onp.array(jax.vmap(find_ind)(*self.cells_list))
        self.I = onp.repeat(inds[:, :, None], inds.shape[1], axis=2).reshape(-1)
        self.J = onp.repeat(inds[:, None, :], inds.shape[1], axis=1).reshape(-1)
        self.cells_list_face_list = []

        for i, boundary_inds in enumerate(self.boundary_inds_list):
            cells_list_face = [cells[boundary_inds[:, 0]] for cells in self.cells_list] 
            inds_face = onp.array(jax.vmap(find_ind)(*cells_list_face)) # (num_selected_faces, num_nodes*vec + ...)
            I_face = onp.repeat(inds_face[:, :, None], inds_face.shape[1], axis=2).reshape(-1)
            J_face = onp.repeat(inds_face[:, None, :], inds_face.shape[1], axis=1).reshape(-1)
            self.I = onp.hstack((self.I, I_face))
            self.J = onp.hstack((self.J, J_face))
            self.cells_list_face_list.append(cells_list_face)
       
     
        self.cells_flat = jax.vmap(lambda *x: jax.flatten_util.ravel_pytree(x)[0])(*self.cells_list) 

        dumb_array_dof = [np.zeros((fe.num_nodes, fe.vec)) for fe in self.fes]
        dumb_array_node = [np.zeros(fe.num_nodes) for fe in self.fes]
        _, self.unflatten_fn_dof = jax.flatten_util.ravel_pytree(dumb_array_dof)
        
        dumb_sol_list = [np.zeros((fe.num_total_nodes, fe.vec)) for fe in self.fes]
        dumb_dofs, self.unflatten_fn_sol_list = jax.flatten_util.ravel_pytree(dumb_sol_list)
        self.num_total_dofs_all_vars = len(dumb_dofs)


        self.num_nodes_cumsum = onp.cumsum([0] + [fe.num_nodes for fe in self.fes])
        self.JxW = onp.transpose(onp.stack([fe.JxW for fe in self.fes]), axes=(1, 0, 2)) 
        self.shape_grads = onp.concatenate([fe.shape_grads for fe in self.fes], axis=2)
        self.v_grads_JxW = onp.concatenate([fe.v_grads_JxW for fe in self.fes], axis=2)

        self.physical_quad_points = self.fes[0].get_physical_quad_points()  

        self.selected_face_shape_grads = []
        self.nanson_scale = []
        self.selected_face_shape_vals = []
        self.physical_surface_quad_points = []
        
        self.me_cell= compute_me_matrix_tet4()

        def get_vol_all_ele(self): 
            vol_all = []
            for ele in self.cells_list[0]: 
                xv = self.fes[0].mesh.points[ele, 0]
                yv = self.fes[0].mesh.points[ele, 1]
                zv = self.fes[0].mesh.points[ele, 2]              
                vol_all.append(compute_volume_tet4( xv, yv, zv))               
            return vol_all 
        
        self.initial_vol = get_vol_all_ele(self)
        self.initial_vol = onp.array(self.initial_vol)


        for boundary_inds in self.boundary_inds_list:
            s_shape_grads = []
            n_scale = []
            s_shape_vals = []
            for fe in self.fes:
                face_shape_grads_physical, nanson_scale = fe.get_face_shape_grads(boundary_inds)  
                selected_face_shape_vals = fe.face_shape_vals[boundary_inds[:, 1]]  
                s_shape_grads.append(face_shape_grads_physical)
                n_scale.append(nanson_scale)
                s_shape_vals.append(selected_face_shape_vals)

            s_shape_grads = onp.concatenate(s_shape_grads, axis=2)
            n_scale = onp.transpose(onp.stack(n_scale), axes=(1, 0, 2))  
            s_shape_vals = onp.concatenate(s_shape_vals, axis=2)
            physical_surface_quad_points = self.fes[0].get_physical_surface_quad_points(boundary_inds) 

            self.selected_face_shape_grads.append(s_shape_grads)
            self.nanson_scale.append(n_scale)
            self.selected_face_shape_vals.append(s_shape_vals)
            self.physical_surface_quad_points.append(physical_surface_quad_points)
        

        self.internal_vars = ()
        self.internal_vars_surfaces = [() for _ in range(len(self.boundary_inds_list))]
        self.custom_init(*self.additional_info)
        self.pre_jit_fns()

    def custom_init(self):
        """Child class should override if more things need to be done in initialization
        """
        pass

    def get_laplace_kernel(self, tensor_map):
        def laplace_kernel(cell_sol_flat, cells_sol_flat_old, cells_dsol_flat_old, cells_d2sol_flat_old, ele_id, extra_info, cell_ini_vol, cell_shape_grads, cell_v_grads_JxW, *cell_internal_vars):

            cell_sol_list = self.unflatten_fn_dof(cell_sol_flat)
            cell_shape_grads = cell_shape_grads[:, :self.fes[0].num_nodes, :]
            cell_sol = cell_sol_list[0]                           
            cell_v_grads_JxW = cell_v_grads_JxW[:, :self.fes[0].num_nodes, :, :]
            vec = self.fes[0].vec        

            u_grads = cell_sol[None, :, :, None] * cell_shape_grads[:, :, None, :]
            u_grads = np.sum(u_grads, axis=1) 
            u_grads_reshape = u_grads.reshape(-1, vec, self.dim)  

            extra_info = np.expand_dims(extra_info, 0)       
            cell_sol_flat_batched = cell_sol_flat[None, :] 
            u_physics = jax.vmap(tensor_map)(u_grads_reshape, ele_id, extra_info, cell_sol_flat_batched, *cell_internal_vars).reshape(u_grads.shape) 
            val = np.sum(u_physics[:, None, :, :] * cell_v_grads_JxW, axis=(0, -1))
            val = jax.flatten_util.ravel_pytree(val)[0]


            dofs_temp = cells_sol_flat_old + self.time_dt*cells_dsol_flat_old+ 0.5*onp.square(self.time_dt)*(1.-2.*self.beta)*cells_d2sol_flat_old
            ddofs_temp = cells_dsol_flat_old +(1.-self.gamma)*self.time_dt*cells_d2sol_flat_old  
            cell_d2sol_flat = 1./self.beta/onp.square(self.time_dt)*(cell_sol_flat-dofs_temp)   
            cell_dsol_flat = ddofs_temp + self.gamma*self.time_dt* cell_d2sol_flat        

            me_single = onp.array( compute_me_matrix_tet4()).reshape(12, 12)
            mass_term = me_single @ cell_d2sol_flat * self.density * cell_ini_vol/20.

            cell_dsol_list = self.unflatten_fn_dof(cell_dsol_flat)
            cell_dsol = cell_dsol_list[0]   
            vel_grads = cell_dsol[None, :, :, None] * cell_shape_grads[:, :, None, :]  
            vel_grads = np.sum(vel_grads, axis=1)  
            vel_grads_reshape = vel_grads.reshape(-1, vec, self.dim)  
            D = 0.5*(vel_grads_reshape+ vel_grads_reshape.T)
            I = np.eye(D.shape[0])  
            F = u_grads_reshape + I
            viscoelastic_stress = 2 * self.eta_s * D + self.eta_v * np.trace(D) * I
            F_inv_T = np.linalg.inv(F).T
            viscoelastic_PK1 = viscoelastic_stress @ F_inv_T
            viscoelastic_force = np.sum(viscoelastic_PK1[:, None, :, :] * cell_v_grads_JxW, axis=(0, -1))
            val_viscoelastic_force = jax.flatten_util.ravel_pytree(viscoelastic_force)[0]
            
            val = val + mass_term + val_viscoelastic_force
            
            return val

        return laplace_kernel


    def get_mass_kernel(self, mass_map):

        def mass_kernel(cell_sol_flat, x, cell_JxW, *cell_internal_vars):

            cell_sol_list = self.unflatten_fn_dof(cell_sol_flat)
            cell_sol = cell_sol_list[0]
            cell_JxW = cell_JxW[0]
            vec = self.fes[0].vec
            # (1, num_nodes, vec) * (num_quads, num_nodes, 1) -> (num_quads, num_nodes, vec) -> (num_quads, vec)
            u = np.sum(cell_sol[None, :, :] * self.fes[0].shape_vals[:, :, None], axis=1)
            u_physics = jax.vmap(mass_map)(u, x, *cell_internal_vars)  # (num_quads, vec)
            # (num_quads, 1, vec) * (num_quads, num_nodes, 1) * (num_quads, 1, 1) -> (num_nodes, vec)
            val = np.sum(u_physics[:, None, :] * self.fes[0].shape_vals[:, :, None] * cell_JxW[:, None, None], axis=0)
            val = jax.flatten_util.ravel_pytree(val)[0] # (num_nodes*vec + ...,)
            return val

        return mass_kernel

    def get_surface_kernel(self, surface_map):

        def surface_kernel(cell_sol_flat, x, face_shape_vals, face_shape_grads, face_nanson_scale, element_index, face_index,  *cell_internal_vars_surface):

            cell_sol_list = self.unflatten_fn_dof(cell_sol_flat)
            cell_sol = cell_sol_list[0]
            face_shape_vals = face_shape_vals[:, :self.fes[0].num_nodes]    # self.fes[0].num_nodes = 4
            face_nanson_scale = face_nanson_scale[0]

            u = np.sum(cell_sol[None, :, :] * face_shape_vals[:, :, None], axis=1)
            num_face_quads = u.shape[0]
            elem_ids = np.full((num_face_quads,), element_index)
            face_ids = np.full((num_face_quads,), face_index)
            u_physics = jax.vmap(surface_map)(u, x, elem_ids, face_ids)

            val = np.sum(u_physics[:, None, :] * face_shape_vals[:, :, None] * face_nanson_scale[:, None, None], axis=0)

            return jax.flatten_util.ravel_pytree(val)[0]

        return surface_kernel
    
    def get_surface_kernel0(self, surface_map0):

        def surface_kernel0(cell_sol_flat, x, face_shape_vals, face_shape_grads, face_nanson_scale,  *cell_internal_vars_surface):

            cell_sol_list = self.unflatten_fn_dof(cell_sol_flat)
            cell_sol = cell_sol_list[0]
            face_shape_vals = face_shape_vals[:, :self.fes[0].num_nodes]    # self.fes[0].num_nodes = 4
            face_nanson_scale = face_nanson_scale[0]

            u = np.sum(cell_sol[None, :, :] * face_shape_vals[:, :, None], axis=1)
            u_physics = jax.vmap(surface_map0)(u, x)

            val = np.sum(u_physics[:, None, :] * face_shape_vals[:, :, None] * face_nanson_scale[:, None, None], axis=0)
            return jax.flatten_util.ravel_pytree(val)[0]

        return surface_kernel0

    def pre_jit_fns(self):
        def value_and_jacfwd(f, x):
            pushfwd = functools.partial(jax.jvp, f, (x, ))
            basis = np.eye(len(x.reshape(-1)), dtype=x.dtype).reshape(-1, *x.shape)
            y, jac = jax.vmap(pushfwd, out_axes=(None, -1))((basis, ))
            return y, jac

        def get_kernel_fn_cell():
            def kernel(cell_sol_flat, cells_sol_flat_old, cells_dsol_flat_old, cells_d2sol_flat_old, ele_id, extra_info, cell_ini_vol, physical_quad_points, cell_shape_grads, cell_JxW, cell_v_grads_JxW, *cell_internal_vars):

                if hasattr(self, 'get_mass_map'):
                    mass_kernel = self.get_mass_kernel(self.get_mass_map())
                    mass_val = mass_kernel(cell_sol_flat, physical_quad_points, cell_JxW, *cell_internal_vars)
                else:
                    mass_val = 0.

                if hasattr(self, 'get_tensor_map'):
                    laplace_kernel = self.get_laplace_kernel(self.get_tensor_map())
                    laplace_val = laplace_kernel(cell_sol_flat, cells_sol_flat_old, cells_dsol_flat_old, cells_d2sol_flat_old, ele_id, extra_info, cell_ini_vol, cell_shape_grads, cell_v_grads_JxW, *cell_internal_vars)
                else:
                    laplace_val = 0.

                if hasattr(self, 'get_universal_kernel'):
                    universal_kernel = self.get_universal_kernel()
                    universal_val = universal_kernel(cell_sol_flat, physical_quad_points, cell_shape_grads, cell_JxW, 
                        cell_v_grads_JxW, *cell_internal_vars)
                else:
                    universal_val = 0.

                return laplace_val + mass_val + universal_val


            def kernel_jac(cell_sol_flat, *args):
                kernel_partial = lambda cell_sol_flat: kernel(cell_sol_flat, *args)
                return value_and_jacfwd(kernel_partial, cell_sol_flat)  

            return kernel, kernel_jac

                           
        def get_kernel_fn_face(ind):
            def kernel(cell_sol_flat, physical_surface_quad_points, face_shape_vals, face_shape_grads, face_nanson_scale, *cell_internal_vars_surface):
                """
                universal_kernel should be able to cover all situations (including surface_kernel).
                surface_kernel is from legacy JAX-FEM. It can still be used, but not mandatory.
                """
                if hasattr(self, 'get_surface_maps'):
                    for group_id, boundary_inds in enumerate(self.boundary_inds_list):
                        for local_face_id, (element_index, face_index) in enumerate(boundary_inds):
                            print('boundary_inds')
                            print(element_index,',', face_index)
                            surface_kernel = self.get_surface_kernel(self.get_surface_maps()[ind])
                            surface_val = surface_kernel(cell_sol_flat, physical_surface_quad_points, face_shape_vals,
                                face_shape_grads, face_nanson_scale, element_index, face_index, *cell_internal_vars_surface)

                else:
                    surface_val = 0.

                if hasattr(self, 'get_surface_maps0'):                 
                    surface_kernel0 = self.get_surface_kernel0(self.get_surface_maps0()[ind])
                    surface_val0 = surface_kernel0(cell_sol_flat, physical_surface_quad_points, face_shape_vals,
                        face_shape_grads, face_nanson_scale, *cell_internal_vars_surface)
                else:
                    surface_val0 = 0.              

                if hasattr(self, 'get_universal_kernels_surface'):
                    universal_kernel = self.get_universal_kernels_surface()[ind]
                    universal_val = universal_kernel(cell_sol_flat, physical_surface_quad_points, face_shape_vals,
                        face_shape_grads, face_nanson_scale, *cell_internal_vars_surface)
                else:
                    universal_val = 0.

                return surface_val + universal_val + surface_val0

            def kernel_jac(cell_sol_flat, *args):
                # return jax.jacfwd(kernel)(cell_sol_flat, *args)
                kernel_partial = lambda cell_sol_flat: kernel(cell_sol_flat, *args)
                return value_and_jacfwd(kernel_partial, cell_sol_flat) 

            return kernel, kernel_jac

        kernel, kernel_jac = get_kernel_fn_cell()
        kernel = jax.jit(jax.vmap(kernel))   
        kernel_jac = jax.jit(jax.vmap(kernel_jac))
        self.kernel = kernel
        self.kernel_jac = kernel_jac

        num_surfaces = len(self.boundary_inds_list)  
              
        if hasattr(self, 'get_surface_maps'):
            assert num_surfaces == len(self.get_surface_maps())
        elif hasattr(self, 'get_surface_maps0'):
            assert num_surfaces == len(self.get_surface_maps0())
        elif hasattr(self, 'get_universal_kernels_surface'):
            assert num_surfaces == len(self.get_universal_kernels_surface()) 
        else:
            assert num_surfaces == 0, "Missing definitions for surface integral"

        

        self.kernel_face = []
        self.kernel_jac_face = []
        for i in range(len(self.boundary_inds_list)):
            kernel_face, kernel_jac_face = get_kernel_fn_face(i)
            kernel_face = jax.jit(jax.vmap(kernel_face))
            kernel_jac_face = jax.jit(jax.vmap(kernel_jac_face))
            self.kernel_face.append(kernel_face)
            self.kernel_jac_face.append(kernel_jac_face)


    

    @timeit
    def split_and_compute_cell(self, cells_sol_flat, cells_sol_flat_old, cells_dsol_flat_old, cells_d2sol_flat_old, ele_id, extra_info, np_version, jac_flag, internal_vars):
        """Volume integral in weak form
        """
        logger.debug(f"In split_and_compute_cell...")
        vmap_fn = self.kernel_jac if jac_flag else self.kernel 
        num_cuts = 20
        if num_cuts > self.num_cells:
            num_cuts = self.num_cells
        batch_size = self.num_cells // num_cuts
        input_collection = [cells_sol_flat, cells_sol_flat_old, cells_dsol_flat_old, cells_d2sol_flat_old, ele_id, extra_info, self.initial_vol, self.physical_quad_points, self.shape_grads, self.JxW, self.v_grads_JxW, *internal_vars]
                       
        if jac_flag:
            values = []
            jacs = []
            for i in range(num_cuts):
                if i < num_cuts - 1:
                    input_col = jax.tree.map(lambda x: x[i * batch_size:(i + 1) * batch_size], input_collection)
                else:
                    input_col = jax.tree.map(lambda x: x[i * batch_size:], input_collection)

                val, jac = vmap_fn(*input_col)
                values.append(val)
                jacs.append(jac)
            values = np_version.vstack(values)
            jacs = np_version.vstack(jacs)
            return values, jacs
        else:
            values = []
            for i in range(num_cuts):
                if i < num_cuts - 1:
                    input_col = jax.tree.map(lambda x: x[i * batch_size:(i + 1) * batch_size], input_collection)
                else:
                    input_col = jax.tree.map(lambda x: x[i * batch_size:], input_collection)

                val = vmap_fn(*input_col)
                values.append(val)
            values = np_version.vstack(values)
            return values

    def compute_face(self, cells_sol_flat, np_version, jac_flag, internal_vars_surfaces):
        """Surface integral in weak form
        """
        if jac_flag:
            values = []
            jacs = []
            for i, boundary_inds in enumerate(self.boundary_inds_list):
                vmap_fn = self.kernel_jac_face[i]
                selected_cell_sols_flat = cells_sol_flat[boundary_inds[:, 0]]  
                input_collection = [selected_cell_sols_flat, self.physical_surface_quad_points[i], self.selected_face_shape_vals[i], 
                                    self.selected_face_shape_grads[i], self.nanson_scale[i], *internal_vars_surfaces[i]]

                val, jac = vmap_fn(*input_collection)
                values.append(val)
                jacs.append(jac)
            return values, jacs
        else:
            values = []
            for i, boundary_inds in enumerate(self.boundary_inds_list):
                vmap_fn = self.kernel_face[i]
                selected_cell_sols_flat = cells_sol_flat[boundary_inds[:, 0]] 
                input_collection = [selected_cell_sols_flat, self.physical_surface_quad_points[i], self.selected_face_shape_vals[i], 
                                    self.selected_face_shape_grads[i], self.nanson_scale[i], *internal_vars_surfaces[i]]
                val = vmap_fn(*input_collection)
                values.append(val)
            return values

    def compute_residual_vars_helper(self, weak_form_flat, weak_form_face_flat):
        # self.num_vars =1
        res_list = [np.zeros((fe.num_total_nodes, fe.vec)) for fe in self.fes]
        weak_form_list = jax.vmap(lambda x: self.unflatten_fn_dof(x))(weak_form_flat) # [(num_cells, num_nodes, vec), ...]
        res_list = [res_list[i].at[self.cells_list[i].reshape(-1)].add(weak_form_list[i].reshape(-1, 
            self.fes[i].vec)) for i in range(self.num_vars)]

                  
        res_list_atBC = [np.zeros_like(r) for r in res_list]
        for ind, cells_list_face in enumerate(self.cells_list_face_list):
            weak_form_face_list = jax.vmap(lambda x: self.unflatten_fn_dof(x))(weak_form_face_flat[ind]) # [(num_selected_faces, num_nodes, vec), ...]
            res_list_atBC = [res_list_atBC[i].at[cells_list_face[i].reshape(-1)].add(weak_form_face_list[i].reshape(-1, 
                self.fes[i].vec)) for i in range(self.num_vars)]   

        ind = self.f_cload[:,0].astype(int)
        ind2 = self.f_cload[:,1].astype(int) # 0,1,2 - dof
        val = self.f_cload[:,2]
        res_list_atBC[0] = res_list_atBC[0].at[ind, ind2].set(val)
        # ---


        res_list = [a + b for a, b in zip(res_list, res_list_atBC)]
        return res_list

    # used in line_search
    def compute_residual_vars(self, sol_list, internal_vars, internal_vars_surfaces):
        logger.debug(f"Computing cell residual...")
        cells_sol_list = [sol[cells] for cells, sol in zip(self.cells_list, sol_list)] 
        cells_sol_flat = jax.vmap(lambda *x: jax.flatten_util.ravel_pytree(x)[0])(*cells_sol_list)
        weak_form_flat = self.split_and_compute_cell(cells_sol_flat, np, False, internal_vars)  
        weak_form_face_flat = self.compute_face(cells_sol_flat, np, False, internal_vars_surfaces)  


        return self.compute_residual_vars_helper(weak_form_flat, weak_form_face_flat)


    def compute_newton_vars(self, sol_list, sol_list_old, dsol_list_old, d2sol_list_old, ele_id, extra_info, internal_vars, internal_vars_surfaces):
        logger.debug(f"Computing cell Jacobian and cell residual...")
        cells_sol_list = [sol[cells] for cells, sol in zip(self.cells_list, sol_list)]
        cells_sol_flat = jax.vmap(lambda *x: jax.flatten_util.ravel_pytree(x)[0])(*cells_sol_list) 

        cells_sol_list_old = [sol[cells] for cells, sol in zip(self.cells_list, sol_list_old)] 
        cells_sol_flat_old = jax.vmap(lambda *x: jax.flatten_util.ravel_pytree(x)[0])(*cells_sol_list_old) 
        cells_dsol_list_old = [sol[cells] for cells, sol in zip(self.cells_list, dsol_list_old)] 
        cells_dsol_flat_old = jax.vmap(lambda *x: jax.flatten_util.ravel_pytree(x)[0])(*cells_dsol_list_old) 
        cells_d2sol_list_old = [sol[cells] for cells, sol in zip(self.cells_list, d2sol_list_old)] 
        cells_d2sol_flat_old = jax.vmap(lambda *x: jax.flatten_util.ravel_pytree(x)[0])(*cells_d2sol_list_old) 

        weak_form_flat, cells_jac_flat = self.split_and_compute_cell(cells_sol_flat, cells_sol_flat_old, cells_dsol_flat_old, cells_d2sol_flat_old, ele_id, extra_info, onp, True, internal_vars)
        self.V = onp.array(cells_jac_flat.reshape(-1))

        weak_form_face_flat, cells_jac_face_flat = self.compute_face(cells_sol_flat, onp, True, internal_vars_surfaces)

        for cells_jac_f_flat in cells_jac_face_flat:
            self.V = onp.hstack((self.V, onp.array(cells_jac_f_flat.reshape(-1))))
         

         
        return self.compute_residual_vars_helper(weak_form_flat, weak_form_face_flat)

    # used in line_search
    def compute_residual(self, sol_list): 
        return self.compute_residual_vars(sol_list, self.internal_vars, self.internal_vars_surfaces)

    def newton_update(self, sol_list, sol_list_old, dsol_list_old, d2sol_list_old, ele_id, extra_info):
        return self.compute_newton_vars(sol_list, sol_list_old, dsol_list_old, d2sol_list_old, ele_id, extra_info, self.internal_vars, self.internal_vars_surfaces)

    def set_params(self, params):
        """Used for solving inverse problems.
        """
        raise NotImplementedError("Child class must implement this function!")
