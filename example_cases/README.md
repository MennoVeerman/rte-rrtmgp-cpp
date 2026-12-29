# Example cases
- small cloudfield: example cloudfield from a 2560 x 2560 x 4000 m3 (dx=dy=dz=20m) large-eddy simulation based on the Rain In Cumulus over the Ocean (RICO) campaign (Van Zanten et al., 2011).
- large cloudfield: example cloudfield from a 102400 x 102400 x 32250 m3 (dx=dy=200m, dz varying from 40m to 500m) large-eddy simulation based on the radiative-convective equilibrium model intercomparison project (RCEMIP; Wing et al., 2018)
- plane-parallel: horizontally homogeneous case based on the RCEMIP specifications, 3.2 x 3.2 x 30 km domain (dx=dy=100m, dz=250m).

All cases have atmospheric background profiles up to 70km, based on the RCEMIP specifications.

The input netcdf files and example output files are stored on Zenodo: https://doi.org/10.5281/zenodo.25747796

The .ini files used to create the example output files are provided in the three case folders (`small_cloudfield`, `large_cloudfield`, `planeparallel`).

### Downloading input and output files (example):
The Zenodo repository contains one zip file per test case, each with an input file (e.g. `small_input.nc`) and an example output file (e.g. `small_output_example.nc`). To download all three cases and place the files in the corresponding folders, run from within this directory:
```
for name in small_cloudfield large_cloudfield planeparallel; do
    wget https://zenodo.org/records/25747796/files/${name}.zip
    unzip ${name}.zip
    rm ${name}.zip
done
```

### Running the test cases (after downloading input files)
1. Compile the code (following the basic instructions) with CUDA enabled
2. Go to the test case directory, e.g. `cd small_cloudfield`
3. Link the executable to test case directory `ln -s {BUILD_DIRECTORY}/rte3d ./`
4. Link the coefficients to test case directory:
   ```
   ln -sf ../../rrtmgp-data/rrtmgp-clouds-sw-bnd.nc cloud_coefficients_sw.nc
   ln -sf ../../rrtmgp-data/rrtmgp-clouds-lw-bnd.nc cloud_coefficients_lw.nc
   ln -sf ../../rrtmgp-data/rrtmgp-gas-sw-g112.nc coefficients_sw.nc
   ln -sf ../../rrtmgp-data/rrtmgp-gas-lw-g128.nc coefficients_lw.nc
   ln -sf ../../data/aerosol_optics_sw.nc
   ln -sf ../../data/aerosol_optics_lw.nc
   ```
5. run the solver from within the test case directory: `./rte3d small`, `./rte3d large`, or `./rte3d planeparallel`


