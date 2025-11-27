# Instruction 

JiSuJi code was developed based on [JAX-FEM](https://github.com/deepmodeling/jax-fem). The active muscle force was calculated based on the submitted paper (JiSuJi model) in JiSuJi_model.py.



## 1. Install
 
Create a conda environment from the given environment_JiSuJi.yml file and activate it:

```python
conda env create -f environment_JiSuJi.yml
conda activate env_JiSuJi
```

It works on both CPU and GPU. For better performance on GPU:

```python
pip uninstall jax jaxlib
pip install -U "jax[cuda12]" 
```


## 2. Calculate muscle force response

To calculate the force response of the ventral syringeal muscle of the Bengalese finch:

```python
cp -p case_spike_response/spike_related_input_benga.dat case_spike_response/spike_related_input.dat
python -m case_spike_response.spike_response_benga
```

To calculate the force response of the dorsal tracheobronchial muscle of the zebra finch:

```python
cp -p case_spike_response/spike_related_input_zebra.dat case_spike_response/spike_related_input.dat
python -m case_spike_response.spike_response_zebra
```

Or you can just run the below line if you directly specify the spike timing in spike_timing.dat file:

```python
t, single_fiber_force = JisuJi("case_spike_response")
```

## 3. Calculate the three-dimensional dynamics of muscle tissue under  stimulation

To calculate the muscle dynamics with stimulation:

```python
python -m case_single_muscle.single_muscle_v10
```





