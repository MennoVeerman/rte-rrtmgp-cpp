# TOML ini file options

All executables take a single argument: the case name. Settings are read from `case_name.ini`, input from `case_name_input.nc`, output written to `case_name_output.nc`.

## Executables

| Short name | Executable           | Source file                                    | Description                                               |
|------------|----------------------|------------------------------------------------|-----------------------------------------------------------|
| **1d**     | `test_rte_rrtmgp`    | `test_rte_rrtmgp.cpp` / `test_rte_rrtmgp.cu`   | 1D solver (CPU, or GPU with `-DUSECUDA=ON`)               |
| **rt**     | `test_rte_rrtmgp_rt` | `test_rte_rrtmgp_rt.cu`                        | Forward and backward ray tracer, and 1D solver (GPU)      |
| **lite**   | `test_rt_lite`       | `test_rt_lite.cu`                              | As **rt**, but reads optical properties from input (GPU)  |

Options that are missing from the ini file get the default value. For **1d** and **rt** whole sections can be left out too; **lite** stops with an error if one of the sections it reads is missing.

Values must have the listed type: `Float` options need a decimal point (`1280.0`, not `1280`), and `int`/`Int` options must not have one. **A value of the wrong type is silently ignored and the default is used**; check the values printed at the start of a run.

## `[clouds]`

| Key                   | Type   | Default | 1d  | rt  | lite | Description |
|-----------------------|--------|---------|-----|-----|------|-------------|
| `liquid_cloud_optics` | `bool` | `false` | x   | x   |      | Include liquid clouds |
| `ice_cloud_optics`    | `bool` | `false` | x   | x   |      | Include ice clouds |
| `delta_cloud`         | `bool` | `false` | x   | x   |      | Delta-scale cloud optical properties |
| `tilted_columns`      | `bool` | `false` |     | x   |      | Use tilted columns; switches on `rt_independent_column` and requires `bw_raytracing = false` |
| `cloud_mie`           | `bool` | `false` |     | x   | x    | Use Mie scattering tables (shortwave, liquid clouds only); **rt** requires `ice_cloud_optics = false` |

## `[aerosols]`

| Key              | Type   | Default | 1d  | rt  | lite | Description |
|------------------|--------|---------|-----|-----|------|-------------|
| `aerosol_optics` | `bool` | `false` | x   | x   |      | Include aerosols |
| `delta_aerosol`  | `bool` | `false` | x   | x   |      | Delta-scale aerosol optical properties |

## `[shortwave]`

| Key                     | Type   | Default | 1d  | rt  | lite | Description |
|-------------------------|--------|---------|-----|-----|------|-------------|
| `shortwave`             | `bool` | `true`  | x   | x   | x    | Compute shortwave fluxes |
| `plane_parallel`        | `bool` | `true`  | x   | x   | x    | Compute 1D (two-stream) fluxes |
| `raytracing`            | `bool` | `true`  |     | x   | x    | Compute ray tracer fluxes |
| `samples`               | `Int`  | `256`   |     | x   | x    | Rays per pixel per g-point; must be a power of 2 |
| `rt_independent_column` | `bool` | `false` |     | x   | x    | Run the ray tracer in independent column mode |
| `single_gpt`            | `int`  | `0`     |     | x   |      | If > 0, solve only this g-point and output its optical properties; otherwise broadband |
| `rng_seed`              | `Int`  | `0`     |     | x   | x    | Random number seed of the ray tracer |

## `[longwave]`

| Key                     | Type    | Default | 1d  | rt  | lite | Description |
|-------------------------|---------|---------|-----|-----|------|-------------|
| `longwave`              | `bool`  | `true`  | x   | x   | x    | Compute longwave fluxes |
| `plane_parallel`        | `bool`  | `true`  | x   | x   | x    | Compute 1D fluxes |
| `raytracing`            | `bool`  | `true`  |     | x   | x    | Compute ray tracer fluxes |
| `samples`               | `Int`   | `22`    |     | x   | x    | Power of 2: 2**`samples` rays per g-point |
| `scattering`            | `bool`  | `true`  |     | x   |      | Include longwave scattering (1D fluxes: two-stream if `true`, no-scattering solution if `false`) |
| `rt_independent_column` | `bool`  | `false` |     | x   | x    | Run the ray tracer in independent column mode |
| `min_mfp_grid_ratio`    | `Float` | `1.0`   |     | x   |      | Only use the ray tracer for g-points where the lowest gas mean free path divided by the horizontal grid spacing exceeds this value; `0.0` uses it for all g-points |
| `single_gpt`            | `int`   | `0`     |     | x   |      | If > 0, solve only this g-point and output its optical properties; otherwise broadband |
| `rng_seed`              | `Int`   | `0`     |     | x   | x    | Random number seed of the ray tracer |

## `[backward]`

| Key               | Type   | Default | 1d  | rt  | lite | Description |
|-------------------|--------|---------|-----|-----|------|-------------|
| `bw_raytracing`   | `bool` | `true`  |     | x   | x    | Run the backward ray tracer |
| `shortwave`       | `bool` | `true`  |     | x   | x    | Compute shortwave radiances |
| `longwave`        | `bool` | `true`  |     | x   | x    | Compute longwave radiances |
| `samples`         | `Int`  | `1`     |     | x   | x    | Rays per camera pixel per g-point |
| `image`           | `bool` | `true`  |     | x   |      | Solve the visible bands and output XYZ tristimulus values |
| `broadband`       | `bool` | `false` |     | x   |      | Output broadband shortwave radiances |
| `infrared_window` | `bool` | `false` |     | x   |      | Also output longwave radiances of the 8-14 micron window |
| `cloud_cam`       | `bool` | `false` |     | x   |      | Output cloud statistics per camera pixel; requires liquid and/or ice cloud optics |
| `lu_albedo`       | `bool` | `false` |     | x   |      | Compute spectral albedo from the land use type in the input file |
| `sw_rng_seed`     | `Int`  | `0`     |     | x   | x    | Random number seed, shortwave |
| `lw_rng_seed`     | `Int`  | `0`     |     | x   | x    | Random number seed, longwave |

**lite** also reads `image`, `broadband` and `lu_albedo` here, and `min_mfp_grid_ratio` in `[longwave]`, but does not use them.

## `[solar_angles]`

| Key   | Type    | Default | 1d  | rt  | lite | Description |
|-------|---------|---------|-----|-----|------|-------------|
| `sza` | `Float` | `-1.0`  | x   | x   | x    | Solar zenith angle (degrees); if >= 0, replaces the value from the input file |
| `azi` | `Float` | `-1.0`  |     | x   | x    | Solar azimuth angle (degrees); if >= 0, replaces the value from the input file |

## `[camera]`

Only read if `bw_raytracing = true`.

| Key                            | Type    | Default               | 1d  | rt  | lite | Description |
|--------------------------------|---------|-----------------------|-----|-----|------|-------------|
| `cam_type`                     | `int`   | `0`                   |     | x   | x    | 0: fisheye camera, 1: rectangular camera, 2: top-of-atmosphere upwelling radiances |
| `cam_field_of_view`            | `Float` | `80.0`                |     | x   | x    | Field of view (degrees) |
| `cam_px`, `cam_py`, `cam_pz`   | `Float` | `0.0`, `0.0`, `100.0` |     | x   | x    | Camera position |
| `cam_nx`, `cam_ny`             | `int`   | `0`, `0`              |     | x   | x    | Image width and height (pixels), or number of zenith and azimuth angles for the fisheye camera |
| `cam_yaw`, `cam_pitch`, `cam_roll` | `Float` | `0.0`, `0.0`, `0.0` |     | x   | x    | Camera orientation (degrees) |

## Example ini files
See `example_cases/` for complete examples.
