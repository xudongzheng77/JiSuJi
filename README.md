# Instruction 

JiSuJi code was developed based on [JAX-FEM](https://github.com/deepmodeling/jax-fem). The active muscle force was calculated based on the submitted paper (JiSuJi model) in JiSuJi_model.py.



## 1. Install
 
Create a conda environment from the given environment_JiSuJi.yml file and activate it:

```python
conda env create -f environment_JiSuJi.yml
conda activate environment_jisuji
```

The installation process may take a couple of minutes to complete, depending on the system and network speed. 

For optimal performance, JiSuJi can be run on a GPU. Install the GPU-enabled version of JAX with:

```bash
pip uninstall -y jax jaxlib
pip install "jax[cuda12]==0.4.30"
```

JiSuJi has been tested on NVIDIA A100 GPU. To verify the installation is correct, run the validation case:

```python
python case_validation/validate.py
```

This command runs a validation simulation and compares the output against the reference results. The simulation takes about 30 seconds to complete. If the installation is successful, it will print `Test case: passed`.



## 2. Calculate muscle force response

To calculate the force response of the ventral syringeal muscle of the Bengalese finch, run:

```python
python -m case_spike_response.spike_response case_spike_response/spike_response_benga.yaml
```

To simulate the force response of the zebra finch dorsal tracheobronchial muscle, use:

```python
spike_response_zebra.yaml
```

To reproduce the force responses reported in the Wexler and Wilson studies, use:

```python
spike_response_wex.yaml
spike_response_wil.yaml
```

The simulation results will be saved in the case_spike_response folder. Each spike-train condition takes approximately 20 seconds to compute.

These simulations should reproduce the datasets used for generating Figures 1 and 2 in the paper.


## 3. Calculate the three-dimensional dynamics of muscle tissue under  stimulation

To calculate the muscle dynamics with stimulation, run:

```python
python muscle.py case_single_muscle/single_muscle.yaml
```

This simulation reproduces the dataset used to generate Figure 3 for a muscle shortening velocity of 10 L<sub>0</sub>/s with muscle stimulation.




