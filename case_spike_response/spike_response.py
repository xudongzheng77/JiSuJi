import sys
import os
import yaml
import shutil

from JiSuJi.JiSuJi_model import JisuJi

if len(sys.argv) < 2:
    print("Usage: python -m case_spike_response.spike_response <input.yaml>")
    sys.exit(1)

with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)

ji  = cfg['jisuji']
out = cfg['outputs']

input_folder      = ji['input_folder']
arrive_times      = ji['arrive_times']
spike_input_file  = ji['spike_related_input']
path_res          = out['path_res']
file_prefix       = out['file_prefix']
time_fmt          = out.get('time_format', '.2f')

if not os.path.exists(path_res):
    os.makedirs(path_res)

# Each arrival-time set occupies every other line of the .inp file.
ap = []
with open(os.path.join(input_folder, arrive_times), "r") as f:
    lines = f.readlines()
for i in range(1, len(lines), 2):
    numbers = [float(x) for x in lines[i].split()]
    ap.append(numbers)

for i in range(len(ap)):
    with open(os.path.join(input_folder, "spike_timing.dat"), "w") as fout:
        for val in ap[i]:
            fout.write(f"{val:{time_fmt}}\n")

    t, single_fiber_force = JisuJi(input_folder, spike_input_file)

    src = os.path.join(input_folder, "alevel.dat")
    dst = os.path.join(path_res, f"{file_prefix}{i}.dat")
    shutil.move(src, dst)
