
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                    
YAML = os.path.join("case_validation", "validate_case.yaml")

ALEVEL_NEW = os.path.join(HERE, "inputs", "alevel.dat")
ALEVEL_REF = os.path.join(HERE, "inputs", "alevel_for_verify.dat")
PLT_NEW = os.path.join(HERE, "res", "res_C_00001.plt")
PLT_REF = os.path.join(HERE, "inputs", "res_C_00001_for_verify.plt")

# round to 2 digits after the decimal point of the scientific-notation mantissa
NDIGITS = 2


def fail(msg):
    print("Test case: FAILED -- " + msg)
    sys.exit(1)


def fmt(x):
    """Format a float in scientific notation truncated to NDIGITS after the
    decimal point, so two values that agree to that precision compare equal."""
    return "{:.{n}e}".format(x, n=NDIGITS)


def read_alevel_col2(path):
    """Return the list of formatted 2nd-column values, skipping the header."""
    if not os.path.exists(path):
        fail("missing file: " + path)
    vals = []
    with open(path) as f:
        lines = f.readlines()
    for line in lines[1:]:                 # skip first (header) line
        parts = line.split()
        if not parts:
            continue
        vals.append(fmt(float(parts[1]))) # second column
    return vals


def read_plt_u(path):
    """Return the list of formatted `u` values for all nodes.

    Tecplot BLOCK / FETETRAHEDRON format: after the 3 header lines, values are
    listed variable-by-variable. Nodal variables (x, y, z, u, v, w) each have N
    values; `u` is the 4th nodal block.
    """
    if not os.path.exists(path):
        fail("missing file: " + path)
    with open(path) as f:
        lines = f.readlines()

    # find N (number of nodes) from the ZONE line
    n_nodes = None
    header_end = 0
    for i, line in enumerate(lines):
        up = line.upper()
        if "N=" in up.replace(" ", ""):
            for tok in line.replace(",", " ").split():
                if tok.upper().startswith("N="):
                    n_nodes = int(tok.split("=")[1])
        if "ZONETYPE" in up:
            header_end = i + 1
            break
    if n_nodes is None:
        fail("could not parse node count (N=) from " + path)

    # flatten the numeric data after the header
    nums = []
    for line in lines[header_end:]:
        for tok in line.split():
            nums.append(float(tok))

    # x, y, z, u  -> u is the 4th block of n_nodes values
    start = 3 * n_nodes
    end = 4 * n_nodes
    if len(nums) < end:
        fail("not enough data in " + path)
    return [fmt(v) for v in nums[start:end]]


def compare(name, new_vals, ref_vals):
    if len(new_vals) != len(ref_vals):
        fail("%s length mismatch: %d vs %d"
             % (name, len(new_vals), len(ref_vals)))
    for i, (a, b) in enumerate(zip(new_vals, ref_vals)):
        if a != b:
            fail("%s differs at entry %d: %s vs %s" % (name, i, a, b))


def run_case():
    """Run the muscle simulation for the validation case.

    The yaml uses paths relative to the repo root, so run from there.
    """
    cmd = [sys.executable, "muscle.py", YAML]
    print("Running: " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        fail("muscle.py exited with code %d" % result.returncode)


def main():
    run_case()
    compare("alevel.dat col2",
            read_alevel_col2(ALEVEL_NEW),
            read_alevel_col2(ALEVEL_REF))
    compare("res_C_00001.plt u",
            read_plt_u(PLT_NEW),
            read_plt_u(PLT_REF))
    print("Test case: passed")


if __name__ == "__main__":
    main()
