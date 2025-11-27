import jax
import numpy as onp
import meshio
import json
import os
import time
from functools import wraps

from JiSuJi import logger
from JiSuJi.generate_mesh import get_meshio_cell_type


def save_sol(fe, sol, sol_file, cell_infos=None, point_infos=None):
    cell_type = get_meshio_cell_type(fe.ele_type)
    sol_dir = os.path.dirname(sol_file)
    os.makedirs(sol_dir, exist_ok=True)
    out_mesh = meshio.Mesh(points=fe.points, cells={cell_type: fe.cells})
    out_mesh.point_data['sol'] = onp.array(sol, dtype=onp.float32)
    if cell_infos is not None:
        for cell_info in cell_infos:
            name, data = cell_info
            assert data.shape == (fe.num_cells,), f"cell data wrong shape, get {data.shape}, while num_cells = {fe.num_cells}"
            out_mesh.cell_data[name] = [onp.array(data, dtype=onp.float32)]
    if point_infos is not None:
        for point_info in point_infos:
            name, data = point_info
            assert len(data) == len(sol), "point data wrong shape!"
            out_mesh.point_data[name] = onp.array(data, dtype=onp.float32)
    out_mesh.write(sol_file)

def save_sol_plt(fe, sol, sol_file, cell_infos=None, point_infos=None):
    cell_type = get_meshio_cell_type(fe.ele_type)
    
    out_mesh = meshio.Mesh(points=fe.points, cells={cell_type: fe.cells})
    cell_block = None
    for cb in out_mesh.cells:
        if cb.type == "tetra":
            cell_block = cb
            break
    res = onp.hstack([out_mesh.points, sol])
    with open(sol_file, "w") as file:
        file.write("VARIABLES = x, y, z, u, v, w \n")
        file.write(f"ZONE T = 'aa', F = FEPOINT, ET = TETRAHEDRON, N = {out_mesh.points.shape[0]}, E = {cell_block.data.shape[0]}\n")
        #file.write(f"ZONE T = 'aa', F = FEPOINT, ET = TETRAHEDRON, N = 9, E = 12 \n")
        
        for row in res:
            file.write(" ".join(f"{val:.6e}" for val in row) + "\n")
        for cell_block in out_mesh.cells:
            for cell in cell_block.data:
                # Write 4 integers per line, add +1 for 1-based indexing (e.g., Tecplot)
                file.write(" ".join(str(int(idx) + 1) for idx in cell) + "\n")

def write_block(file, data):
    data = onp.asarray(data, dtype=float)   # JAX → NumPy
    n = len(data)
    n_full = (n // 5) * 5  # largest multiple of 5 <= n
    # full rows
    arr_full = data[:n_full].reshape(-1, 5)
    if arr_full.size > 0:
        onp.savetxt(file, arr_full, fmt="%.6e")
    # remainder (0..4 entries)
    arr_rem = data[n_full:]
    if arr_rem.size > 0:
        file.write(" ".join(f"{val:.6e}" for val in arr_rem) + "\n")

def save_sol_stress_plt(fe, sol, sigma, sol_file, cell_infos=None, point_infos=None):
    cell_type = get_meshio_cell_type(fe.ele_type)
    
    out_mesh = meshio.Mesh(points=fe.points, cells={cell_type: fe.cells})
    num_nodes = out_mesh.points.shape[0]
    num_cells = sigma.shape[0]
    x = out_mesh.points[:, 0]
    y = out_mesh.points[:, 1]
    z = out_mesh.points[:, 2]
    u = sol[:, 0]
    v = sol[:, 1]
    w = sol[:, 2]

    # Cell-centered: stress components (3x3)
    sxx = sigma[:, 0, 0]
    syy = sigma[:, 1, 1]
    szz = sigma[:, 2, 2]
    sxy = sigma[:, 0, 1]
    syz = sigma[:, 1, 2]
    szx = sigma[:, 2, 0]


    with open(sol_file, "w") as file:
        file.write("VARIABLES = x, y, z, u, v, w, sxx, syy, szz, sxy, syz, szx \n")
        file.write(f"ZONE T='aa', N={num_nodes}, E={num_cells}\n")
        file.write("ZONETYPE = FETETRAHEDRON, DATAPACKING = BLOCK, VARLOCATION=([7-12]=CELLCENTERED)  \n")
        
        for arr in [x, y, z, u, v, w]:
            write_block(file, arr)
        
        # Write cell-centered stress variables
        for arr in [sxx, syy, szz, sxy, syz, szx]:
            write_block(file, arr)
        
        # Write connectivity
        for cell_block in out_mesh.cells:
            for cell in cell_block.data:
                file.write(" ".join(str(int(idx) + 1) for idx in cell) + "\n")


def modify_vtu_file(input_file_path, output_file_path):
    """Convert version 2.2 of vtu file to version 1.0
    meshio does not accept version 2.2, raising error of
    meshio._exceptions.ReadError: Unknown VTU file version '2.2'.
    """
    fin = open(input_file_path, "r")
    fout = open(output_file_path, "w")
    for line in fin:
        fout.write(line.replace('<VTKFile type="UnstructuredGrid" version="2.2">', '<VTKFile type="UnstructuredGrid" version="1.0">'))
    fin.close()
    fout.close()


def read_abaqus_and_write_vtk(abaqus_file, vtk_file):
    """Used for a quick inspection. Paraview can't open .inp file so we convert it to .vtu
    """
    meshio_mesh = meshio.read(abaqus_file)
    meshio_mesh.write(vtk_file)


def json_parse(json_filepath):
    with open(json_filepath) as f:
        args = json.load(f)
    json_formatted_str = json.dumps(args, indent=4)
    print(json_formatted_str)
    return args


def make_video(data_dir):
    # The command -pix_fmt yuv420p is to ensure preview of video on Mac OS is
    # enabled
    # https://apple.stackexchange.com/questions/166553/why-wont-video-from-ffmpeg-show-in-quicktime-imovie-or-quick-preview
    # The command -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" is to solve the following
    # "not-divisible-by-2" problem
    # https://stackoverflow.com/questions/20847674/ffmpeg-libx264-height-not-divisible-by-2
    # -y means always overwrite


    os.system(
        f'ffmpeg -y -framerate 10 -i {data_dir}/png/tmp/u.%04d.png -pix_fmt yuv420p -vf \
               "crop=trunc(iw/2)*2:trunc(ih/2)*2" {data_dir}/mp4/test.mp4') # noqa


# A simpler decorator for printing the timing results of a function
def timeit(func):

    @wraps(func)
    def timeit_wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        total_time = end_time - start_time
        logger.debug(f'Function {func.__name__} took {total_time:.4f} seconds')
        return result

    return timeit_wrapper


# Wrapper for writing timing results to a file
def walltime(txt_dir=None, filename=None):

    def decorate(func):

        def wrapper(*list_args, **keyword_args):
            start_time = time.time()
            return_values = func(*list_args, **keyword_args)
            end_time = time.time()
            time_elapsed = end_time - start_time
            platform = jax.lib.xla_bridge.get_backend().platform
            logger.info(
                f"Time elapsed {time_elapsed} of function {func.__name__} "
                f"on platform {platform}"
            )
            if txt_dir is not None:
                os.makedirs(txt_dir, exist_ok=True)
                fname = 'walltime'
                if filename is not None:
                    fname = filename
                with open(os.path.join(txt_dir, f"{fname}_{platform}.txt"),
                          'w') as f:
                    f.write(f'{start_time}, {end_time}, {time_elapsed}\n')
            return return_values

        return wrapper

    return decorate
