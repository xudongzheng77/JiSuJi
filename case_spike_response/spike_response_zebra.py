from JiSuJi.JiSuJi_model import JisuJi
import shutil


# t, single_fiber_force = JisuJi("case_spike_response")

# sys.exit()

ap = []
with open("case_spike_response/arrive_times_zebra.inp", "r") as f:
    lines = f.readlines()
for i in range(1, len(lines), 2):
    # split line into numbers, convert to float
    numbers = [float(x) for x in lines[i].split()]
    ap.append(numbers)

# print('ap',ap)

for i in range(len(ap)):
# for i in range(2):
    with open("case_spike_response/spike_timing.dat", "w") as fout:
        for val in ap[i]:
            # write numbers in full numeric form, one per line
            fout.write(f"{val:.5f}\n") 
        
    t, single_fiber_force = JisuJi("case_spike_response")

    src = "case_spike_response/alevel.dat"
    dst = f"case_spike_response/zf_{i}.dat"
    shutil.move(src, dst)   # move = rename





