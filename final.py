# Final Project
# Predicting Where a Tornado Will Form
# Maddy St. Charles
# Climate 411

import csv
import numpy as np
from scipy.interpolate import RBFInterpolator
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Initializations ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Defining and initializing the grid

# First, import atmospheric data for the three stations (Springfield, Topeka, and Norman NWS offices)
# data is from University of Wyoming Atmospheric Science Radiosonde Archive on May 22, 2011 at 12Z
def load_data(filename):
    '''
    Parameters
        filename: a string that represents the name of the csv file containing the necessary atmospheric data
        
    This function reads in a csv file containing atmospheric data from the University of Wyoming Atmospheric
    Science Radiosonde Archive. It pulls out the data that corresponds with air pressure, geopotential 
    heights, air temperature, mixing ratio, and wind direction and speed and assigns them to a variable that
    is returned and can be used later. It also caluclates the potential temperature at each height and 
    returns the results. Note that mixing ratio is divided by 1000 to convert from g/kg to kg/kg. 
    '''
    # load in the csv file
    with open(filename, mode='r', newline='', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader) # skip the first line in the file
        headers = [h.strip() for h in next(reader)]
        
        data = {h: [] for h in headers}
        for row in reader:
            for h, val in zip(headers, row):
                val = val.strip()
                if val == '':
                    data[h].append(np.nan) # for if values are missing
                else:
                    try:
                        data[h].append(float(val))
                    except ValueError:
                        data[h].append(val)

    # pull out the data from the file
    pressure = np.array(data['pressure_hPa'], dtype=float)
    geo_height = np.array(data['geopotential height_m'], dtype=float)
    temp_c = np.array(data['temperature_C'], dtype=float)
    mixing_ratio = np.array(data['mixing ratio_g/kg'], dtype=float)
    wind_dir = np.array(data['wind direction_degree'], dtype=float)
    wind_speed = np.array(data['wind speed_m/s'], dtype=float)

    # calculate potential temperature
    temp_k = temp_c + 273.15
    theta = temp_k * (1000 / pressure) ** 0.286

    # return as a dictionary because some values might not have the same index
    return {
        "pressure": pressure,
        "geo_height": geo_height,
        "theta": theta,
        "mixing_ratio": mixing_ratio / 1000,
        "wind_dir": wind_dir,
        "wind_speed": wind_speed,
    }

# Initialize a vertical column for each grid block so we can iterate from the surface up

def sample_to_nlayers(station, n_levels=50, top_pressure=100):
    '''
    Parameters
        station: a dictionary containing the 1D sounding arrays from load_data()
        n_levels: an integer representing the number of evenly spaced vertical pressure levels (default is 50)
        top_pressure: an integer or float representing the top pressure level in hPa for the column (default is 100)

      This function resamples a station's vertical sounding profile and makes it into a uniform pressure grid of a 
      given number of levels from the surface pressure all the way up to a given top_pressure. The function 
      includes a feature that ignores any missing values during the interpolation. 
    '''
    p = station["pressure"]
    target_p = np.linspace(p[0], top_pressure, n_levels)

    # set up for np.interp (needs ascending values)
    if p[0] > p[-1]:
        p_ascend = p[::-1]
        target_ascend = target_p[::-1]
        flip_back = True
    else:
        p_ascend = p
        target_ascend = target_p
        flip_back = False

    out = {"pressure": target_p}
    for key in ["geo_height", "theta", "mixing_ratio", "wind_dir", "wind_speed"]:
        y_ascend = station[key][::-1] if flip_back else station[key]
        valid = (~np.isnan(p_ascend)) & (~np.isnan(y_ascend))
        if np.sum(valid) >= 2:
            interp_ascend = np.interp(target_ascend, p_ascend[valid], y_ascend[valid])
            out[key] = interp_ascend[::-1] if flip_back else interp_ascend
        else:
            out[key] = np.full(n_levels, np.nan, dtype=float)
    return out


# Read in the data from the three stations using load_data()
spr_data = load_data('springfielddata.csv')
top_data = load_data('topekadata.csv')
nor_data = load_data('normandata.csv')

# resample each station so they have the same number of vertical layers
spr = sample_to_nlayers(spr_data, 50)
top = sample_to_nlayers(top_data, 50)
nor = sample_to_nlayers(nor_data, 50)

# include the surface data for each station (elevation and surface pressure)
spr_surface = np.array([387, 965])
top_surface = np.array([270, 975])
nor_surface = np.array([345, 966])

# Build the grid that represents this area of the Great Plains
nrows = 18
ncols = 15
n_levels = len(spr["pressure"])
known_coords = np.array([[8,14], [17,5], [0,0]]) # Springfield, Topeka, Norman respectively
grid_r, grid_c = np.mgrid[0:nrows, 0:ncols]
all_coords = np.column_stack([grid_r.ravel(), grid_c.ravel()])

# interpolate surface grid (including elevation and surface pressure)
sfc_grid = RBFInterpolator(known_coords, np.vstack([spr_surface, top_surface, nor_surface]), 
                           kernel='linear')(all_coords).reshape(nrows, ncols, 2)

# interpolate 3D column arrays (shape is (18, 15, n_levels=50))
p_col = np.zeros((nrows, ncols, n_levels))
z_col = np.zeros((nrows, ncols, n_levels))
theta_col = np.zeros((nrows, ncols, n_levels))
qv_col = np.zeros((nrows, ncols, n_levels))
wind_dir_col = np.zeros((nrows, ncols, n_levels))
wind_speed_col = np.zeros((nrows, ncols, n_levels))

for k in range(n_levels):
    p_col[:,:,k] = RBFInterpolator(known_coords, [spr["pressure"][k], top["pressure"][k], nor["pressure"][k]],
                                   kernel='linear')(all_coords).reshape(nrows, ncols)
    z_col[:,:,k] = RBFInterpolator(known_coords, [spr["geo_height"][k], top["geo_height"][k], nor["geo_height"][k]],
                                       kernel='linear')(all_coords).reshape(nrows, ncols)
    theta_col[:,:,k] = RBFInterpolator(known_coords, [spr["theta"][k], top["theta"][k], nor["theta"][k]],
                                   kernel='linear')(all_coords).reshape(nrows, ncols)
    qv_col[:,:,k] = RBFInterpolator(known_coords, [spr["mixing_ratio"][k], top["mixing_ratio"][k], nor["mixing_ratio"][k]],
                                       kernel='linear')(all_coords).reshape(nrows, ncols)
    wind_dir_col[:,:,k] = RBFInterpolator(known_coords, [spr["wind_dir"][k], top["wind_dir"][k], nor["wind_dir"][k]],
                                       kernel='linear')(all_coords).reshape(nrows, ncols)
    wind_speed_col[:,:,k] = RBFInterpolator(known_coords, [spr["wind_speed"][k], top["wind_speed"][k], nor["wind_speed"][k]],
                                       kernel='linear')(all_coords).reshape(nrows, ncols)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Mixed-Layer LCL & Parcel Lifting ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# (writing a bunch of functions to calculate different atompspheric parameters)

# Calculate the mixed-layer lifiting condensation level (mlLCL)
def mlLCL(p_prof, z_prof, theta_prof, r_prof, p0, elevation):
    '''
    Parameters
        p_prof: a 1D array of vertical pressure levels (hPa)
        z_prof: a 1D array of geopotential heights (m) corresponding to the pressure levels
        theta_prof: a 1D array of potential temperatures (K) corresponding to the pressure levels
        r_prof: a 1D array of water vapor mixing ratios (kg/kg) corresponding to the pressure levels
        p0: an integer or float representing the surface pressure (hPa)
        elevation: an integer or float representing the station's elevation above sea level (m)

    This function calculates the pressure-weighted mixed-layer potential temperature and mixing 
    ratio over the lowest 100hPa, and it also estimates the lifting condensation level's temperature
    and pressure using the Bolton approximation. The function also interpolates the LCL height above
    ground level for the grid blocks. 
    '''
    # filter out values that can't be used
    mask = (
        (p_prof >= p0 - 100) & (p_prof <= p0) & (~np.isnan(p_prof)) & (~np.isnan(theta_prof)) & (~np.isnan(r_prof))
    )
    if not np.any(mask):
        return np.nan, np.nan, np.nan, np.nan, np.nan

    # calculate pressure-weighted average of theta and mixing ratio r
    p_w = p_prof[mask]
    theta_ml = np.sum(theta_prof[mask] * p_w) / np.sum(p_w)
    r_ml = np.sum(r_prof[mask] * p_w) / np.sum(p_w)

    # calculate surface parcel temp (K) and vapor pressure (hPa)
    t0 = theta_ml * (p0 / 1000) ** 0.286
    e0 = (r_ml * p0) / (0.622 + r_ml)

    # calculate dew point (K), Bolton LCL temp (K), LCL pressure (hPa)
    ln_term = np.log(e0 / 6.112)
    td0 = (243.5 * ln_term) / (17.67 - ln_term) + 273.15
    t_lcl = 1 / (1 / (td0 - 56) + np.log(t0 / td0) / 800) + 56
    p_lcl = p0 * (t_lcl / t0) ** 3.5

    # log-linear interpolation of p_lcl against (p, z) (values must be ascending)
    valid_pz = (~np.isnan(p_prof)) & (~np.isnan(z_prof)) & (p_prof > 0)
    p_asc = p_prof[valid_pz][::-1]
    z_asc = z_prof[valid_pz][::-1]
    z_lcl_geo = np.interp(np.log(p_lcl), np.log(p_asc), z_asc)
    ml_lcl_agl = z_lcl_geo - elevation

    return theta_ml, r_ml, p_lcl, t_lcl, ml_lcl_agl

# Column arrays to fill from the surface (k=0) upward
z_agl_col = np.zeros((nrows, ncols, n_levels))
t_env_col = np.zeros((nrows, ncols, n_levels))
u_col = np.zeros((nrows, ncols, n_levels))
v_col = np.zeros((nrows, ncols, n_levels))

# 2D grids for mixed-layer values and mlLCL
theta_ml_grid = np.full((nrows, ncols), np.nan)
r_ml_grid = np.full((nrows, ncols), np.nan)
p_lcl_grid = np.full((nrows, ncols), np.nan)
ml_lcl_grid = np.full((nrows, ncols), np.nan)

# initialize column arrays for virtual temperature
tp_col = np.full((nrows, ncols, n_levels), np.nan)
tv_parcel_col = np.full((nrows, ncols, n_levels), np.nan)

Rd = 287.05 # J/kg*K
cp = 1005.7 # J/kg*K
Lv = 2.501e6 # J/kg

def sat_mix_rat(t_kelvin, p_hpa):
   '''
    Parameters
        t_kelvin: an integer or float that represents the temperature of an air parcel in K
        p_hpa: an integer or float that represents the pressure of an air parcel in hPa

    This function calculates the saturated mixing ratio of an air parcel given its temperature in Kelvin
    and its pressure in hPa.
   '''
    # filter out values that can't be used
   if not (np.isfinite(t_kelvin) and np.isfinite(p_hpa)) or p_hpa <= 0:
    return np.nan

   tc = t_kelvin - 273.15
   denom_t = tc + 243.5
   if abs(denom_t) < 1e-6:
       return np.nan

   # clip exponent to avoid overflow/underflow at extreme temps
   exponent = np.clip((17.67*tc) / denom_t, -70, 70)
   es = 6.112 * np.exp(exponent)
   return 0.622 * es / max(p_hpa - es, 1e-6)

def moist_lapse_rate(t_kelvin, p_hpa):
    '''
    Parameters
        t_kelvin: an integer or float that represents the temperature of an air parcel in K
        p_hpa: an integer or float that represents the pressure of an air parcel in hPa

    This function calculates the moist lapse rate given an air parcel's temperature in K and pressure in hPa
    '''

    rs = sat_mix_rat(t_kelvin, p_hpa)
    p_pa = p_hpa * 100
    num = Rd * t_kelvin + Lv * rs
    den = p_pa * (cp + (0.622 * Lv**2 * rs) / (Rd * t_kelvin**2))
    return num / den

def step_moist_adiabat(p0_hpa, t0_k, p_target, step_hpa=5):
    '''
    Parameters
        p0_hpa: an integer or float representing the starting air pressure (hPa)
        t0_k: an integer of float representing the starting temperature of the parcel (K)
        p_target: an integer or float representing the target ending pressure (hPa)
        step_hpa: an integer or float representing the pressure step size (hPa) for integration (default is 5)

    This function integrates the temperature from the given starting pressure up to the given ending pressure
    along a moist adiabat using Euler steps with moist_lapse_rate(), and it returns the parcel temp (K) at the 
    target pressure. It will return np.nan if it calculates an invalid result.
    '''
    # filter out values that can't be used
    if not (np.isfinite(p0_hpa) and np.isfinite(t0_k) and np.isfinite(p_target)):
        return np.nan
    if p_target >= p0_hpa:
        return t0_k
    
    p_current = float(p0_hpa)
    t_current = float(t0_k)

    # euler steps
    while p_current > p_target:
        if not np.isfinite(t_current) or t_current < 150:
            return np.nan
        p_next = max(p_current - step_hpa, p_target)
        dp_pa = (p_next - p_current) * 100 # negative when moving upward
        t_current = t_current + moist_lapse_rate(t_current, p_current) * dp_pa
        p_current = p_next
        
    return t_current if (np.isfinite(t_current) and t_current >= 150) else np.nan

def lcl_single_level(t0, r0, p0):
    '''
    Parameters
        t0: an integer or float representing the starting temperature of a parcel in K
        r0: an integer or float representing the starting mixing ratio of a parcel in kg/kg
        p0: an integer or float representing the starting pressure of a parcel in hPa
    
        This function calculates the temperature and pressure of the lifting condensation level for an
        unaveraged parcel starting at a pressure p0 with temperature t0 and mixing ratio r0.
    '''
    # filter out values that can't be used
    if not (np.isfinite(t0) and np.isfinite(r0) and np.isfinite(p0)):
        return np.nan, np.nan
    if r0 <= 0 or p0 <=0:
        return np.nan, np.nan

    e0 = (r0 * p0) / (0.622 + r0)
    if e0 <= 6.112 * np.exp(-70):
        return np.nan, np.nan

    ln_term = np.log(e0 / 6.112)
    denom = 17.67 - ln_term
    if abs(denom) < 1e-6:
        return np.nan, np.nan

    td = (243.5 * ln_term) / denom + 273.15
    if td <= 56 or td >= t0:
        # this means it's already saturated or near saturation at the starting level
        return t0, p0

    t_lcl = 1 / (1 / (td - 56) + np.log(t0 / td) / 800) + 56
    theta0 = t0 * (1000 / p0) ** 0.286
    p_lcl = 1000 * (t_lcl / theta0) ** (1 / 0.286)
    return t_lcl, p_lcl

def lifting_parcel(p_prof, z_agl_prof, t_env_prof, tv_env_prof, r_prof, start_idx):
    '''
    Parameters
        p_prof: a 1D array of vertical air pressure levels (hPa)
        z_agl_prof: a 1D array of heights above ground level (m) corresponding to p_prof
        t_env_prof: a 1D array of environmental air temps (K) corresponding to p_prof
        tv_env_prof: a 1D array of environmental virtual temps (K) corresponding to p_prof
        r_prof: a 1D array of water vapor mixing ratios (kg/kg) corresponding to p_prof
        start_idx: an integer index representing the starting vertical level from which the parcel 
            is lifted

    This function lifts a parcel from a given start_idx upaward and calculates the cape, cin, and
    equilibrium level given a pressure, height above ground level, environmental temperature, 
    virtual environmental temperature, and mixing ratio. 
    '''
    nlvl = len(p_prof)
    p_start = p_prof[start_idx]
    t_start = t_env_prof[start_idx]
    r_start = r_prof[start_idx] if np.isfinite(r_prof[start_idx]) else 0.0

    # filter out values that can't be used
    if not (np.isfinite(p_start) and np.isfinite(t_start)):
        return 0.0, 0.0, np.nan

    theta_start = t_start * (1000 / p_start) ** 0.286
    t_lcl, p_lcl = lcl_single_level(t_start, r_start, p_start)

    tv_parcel = np.full(nlvl, np.nan)
    for k in range(start_idx, nlvl):
        pk = p_prof[k]
        if not np.isfinite(pk):
            continue
        if np.isfinite(p_lcl) and pk >= p_lcl:
            tp_k = theta_start * (pk / 1000) ** 0.286
            tv_parcel[k] = tp_k * (1 + 0.61 * r_start)
        elif np.isfinite(p_lcl) and np.isfinite(t_lcl):
            tp_k = step_moist_adiabat(p_lcl, t_lcl, pk, step_hpa=5)
            rs_k = sat_mix_rat(tp_k, pk)
            tv_parcel[k] = tp_k * (1 + 0.61 * rs_k)

    buoyancy = 9.807 * (tv_parcel - tv_env_prof) / tv_env_prof
    dz = np.abs(np.gradient(z_agl_prof))

    # first level above start_idx and at/above LCL with positive buoyancy --> LFC
    lfc_mask = (np.arange(nlvl) > start_idx) & np.isfinite(buoyancy) & (buoyancy > 0.0)
    if np.isfinite(p_lcl):
        lfc_mask = lfc_mask & (p_prof <= p_lcl)
        potential_lfc = np.where(lfc_mask)[0]

    if len(potential_lfc) == 0:
        return 0.0, 0.0, np.nan

    lfc_idx = potential_lfc[0]

    # cape = positive buoyancy energy at/above LCL
    pos_mask = (np.arange(nlvl) >= lfc_idx) & np.isfinite(buoyancy) & (buoyancy > 0.0) & np.isfinite(dz)
    cape = float(np.sum(buoyancy[pos_mask] * dz[pos_mask]))
    # cin = negative buoyancy energy between start_idx and LFC
    cin_mask = ((np.arange(nlvl) >= start_idx) & (np.arange(nlvl) < lfc_idx) & np.isfinite(buoyancy) & (buoyancy < 0) & np.isfinite(dz))
    cin = float(np.sum(buoyancy[cin_mask] * dz[cin_mask]))

    # equilibrium level = highest level with positive buoyancy; linearly interpolated to B = 0
    pos_indices = np.where(pos_mask)[0]
    if len(pos_indices) == 0:
        el_z_agl = np.nan
    else:
        last_pos = pos_indices[-1]
        if (last_pos+1 < nlvl and np.isfinite(buoyancy[last_pos]) and np.isfinite(buoyancy[last_pos+1]) and 
            buoyancy[last_pos] - buoyancy[last_pos+1] != 0.0):
            frac = buoyancy[last_pos] / (buoyancy[last_pos] - buoyancy[last_pos+1])
            el_z_agl = float(z_agl_prof[last_pos]+np.clip(frac, 0.0, 1.0)*(z_agl_prof[last_pos+1] - z_agl_prof[last_pos]))
        else: 
            el_z_agl = float(z_agl_prof[last_pos])

    return cape, cin, el_z_agl

# define grids for CAPE and CIN
cape_grid = np.full((nrows, ncols), np.nan)
cin_grid = np.full((nrows, ncols), np.nan)

# define grids for equilibrium level, muCAPE, and muCIN
eil_bottom_grid = np.full((nrows, ncols), np.nan)
eil_top_grid = np.full((nrows, ncols), np.nan)
mu_el_grid = np.full((nrows, ncols), np.nan)
mu_cape_grid = np.full((nrows, ncols), np.nan)

# define grids for ESRH and EBWD
esrh_grid = np.full((nrows, ncols), np.nan)
ebwd_grid = np.full((nrows, ncols), np.nan)

# massive loop to calculate all the relevant values for each grid block, using the functions defined above
# evaluates thermodynamics, effective inflow layer, helicity, and shear for each grid block
for r in range(nrows):
    for c in range(ncols):
        station_elev = sfc_grid[r, c, 0]
        p0 = sfc_grid[r, c, 1]

        # convert heights to AGL and wind direction and speed to components of (u, v)
        for k in range(n_levels):
            z_agl_col[r, c, k] = z_col[r, c, k] - station_elev
            t_env_col[r, c, k] = theta_col[r, c, k] * (p_col[r, c, k] / 1000) ** 0.286

            dir_rad = np.radians(wind_dir_col[r, c, k])
            speed = wind_speed_col[r, c, k]
            u_col[r, c, k] = -speed * np.sin(dir_rad)
            v_col[r, c, k] = -speed * np.cos(dir_rad)

        # compute properties of the mixed layer and LCL
        th_ml, r_ml, p_lcl, t_lcl, ml_lcl = mlLCL(p_col[r,c], z_col[r,c], theta_col[r,c], qv_col[r,c], p0, station_elev)
        theta_ml_grid[r,c] = th_ml
        r_ml_grid[r,c] = r_ml
        p_lcl_grid[r,c] = p_lcl
        ml_lcl_grid[r,c] = ml_lcl

        # dry adiabatic lift of the mixed-layer parcel below LCL, moist adiabatic above
        for k in range(n_levels):
            pk = p_col[r, c, k]
            if np.isnan(pk) or np.isnan(p_lcl):
                continue
            if pk >= p_lcl:
                # below LCL, use dry adiabatic
                tp_k = th_ml * (pk / 1000) ** 0.286
                tv_k = tp_k * (1 + 0.61 * r_ml)
            else:
                # above LCL, use moist adiabatic from the LCL
                tp_k = step_moist_adiabat(p_lcl, t_lcl, pk, step_hpa=5)
                rs_k = sat_mix_rat(tp_k, pk)
                tv_k = tp_k * (1 + 0.61 * rs_k)

            tp_col[r, c, k] = tp_k
            tv_parcel_col[r, c, k] = tv_k

        # environmental virtual temp for this column
        r_env_col = np.where(np.isfinite(qv_col[r, c]), qv_col[r, c], 0.0)
        tv_env_col = t_env_col[r, c] * (1 + 0.61 * r_env_col)

        # buoyancy B_i (m/s2) and layer thickness dz (m)
        buoyancy = 9.807 * (tv_parcel_col[r, c] - tv_env_col) / tv_env_col
        dz = np.abs(np.gradient(z_agl_col[r, c]))

        # find level of free convection (LFC), first level above LCL where B > 0
        potential_lfc = np.where(np.isfinite(p_lcl) & (p_col[r, c] <= p_lcl) & np.isfinite(buoyancy)
                                  & (buoyancy > 0.0))[0]

        # find level of free convection and integrate for mlCAPE and mlCIN
        if len(potential_lfc) > 0:
            lfc_idx = potential_lfc[0]
            # mlCAPE = sum of positive buoyancy energy
            cape_mask = np.isfinite(buoyancy) & (buoyancy > 0) & np.isfinite(dz)
            cape_grid[r, c] = np.sum(buoyancy[cape_mask] * dz[cape_mask])
            # mlCIN = sum of negative buoyancy energy below LFC
            cin_mask = ((np.arange(n_levels) < lfc_idx) & np.isfinite(buoyancy) & (buoyancy < 0) & np.isfinite(dz))
            cin_grid[r,c] = np.sum(buoyancy[cin_mask] * dz[cin_mask])
        else:
            cape_grid[r,c] = 0
            cin_grid[r,c] = 0


        r_env_col = np.where(np.isfinite(qv_col[r,c]), qv_col[r,c], 0.0)
        tv_env_col = t_env_col[r,c] * (1 + 0.61 * r_env_col)

        # lift the possible parcels in the lowest 300hPa range to find muCAPE, muEL, and EIL
        inflow_indices = []
        best_cape = -1
        best_el = np.nan

        for k in range(n_levels):
            pk = p_col[r, c, k]
            if not np.isfinite(pk) or pk < (p0 - 300.0):
                continue

            cape_k, cin_k, el_k = lifting_parcel(p_col[r,c], z_agl_col[r,c], t_env_col[r,c], tv_env_col, qv_col[r,c], k)

            if cape_k >= 100 and cin_k >= -250:
                inflow_indices.append(k)

            if cape_k > best_cape:
                best_cape = cape_k
                best_el = el_k

        if len(inflow_indices) > 0:
            eil_bottom_grid[r,c] = z_agl_col[r, c, inflow_indices[0]]
            eil_top_grid[r,c] = z_agl_col[r,c, inflow_indices[-1]]

        mu_cape_grid[r,c] = max(best_cape, 0) if best_cape >= 0 else 0
        mu_el_grid[r,c] = best_el

        # esrh and ebwd (estimating Bunkers storm motion with 0-6km mean wind and 0-6km shear)
        z_prof = z_agl_col[r,c]
        u_prof = u_col[r,c]
        v_prof = v_col[r,c]

        valid_w = np.isfinite(z_prof) & np.isfinite(u_prof) & np.isfinite(v_prof)
        if np.sum(valid_w) >=2:
            # ensure height agl is monotonically increasing
            order_z = np.argsort(z_prof[valid_w])
            z_s = z_prof[valid_w][order_z]
            u_s = u_prof[valid_w][order_z]
            v_s = v_prof[valid_w][order_z]

            # interpolate u and v for every 100m up to 6000m
            z_100 = np.arange(0, 6000+1, 100)
            u_100 = np.interp(z_100, z_s, u_s)
            v_100 = np.interp(z_100, z_s, v_s)

            u_0_6 = np.mean(u_100)
            v_0_6 = np.mean(v_100)

            # 0-600m and 5500-6000m mean winds --> 0-6 km shear vector
            m_0_500 = (z_100 >= 0) & (z_100 <= 500)
            m_5500_6000 = (z_100 >= 5500) & (z_100 <= 6000)

            du_0_6 = np.mean(u_100[m_5500_6000]) - np.mean(u_100[m_0_500])
            dv_0_6 = np.mean(v_100[m_5500_6000]) - np.mean(v_100[m_0_500])
            shear_mag = np.hypot(du_0_6, dv_0_6)

            if shear_mag > 1e-6:
                cu = u_0_6 + 7.5 * (dv_0_6 / shear_mag)
                cv = v_0_6 - 7.5 * (du_0_6 / shear_mag)
            else:
                cu, cv = u_0_6, v_0_6

            # integrate for storm relative helicity (ESRH) across the EIL and calculate effectuve bulk wind difference (EBWD)
            z_bot = eil_bottom_grid[r,c]
            z_top = eil_top_grid[r,c]

            if np.isfinite(z_bot) and np.isfinite(z_top) and z_top > z_bot:
                in_eil = (z_s >= z_bot) & (z_s <= z_top)
                u_eil = u_s[in_eil]
                v_eil = v_s[in_eil]

                if len(u_eil) >= 2:
                    u_avg = 0.5 *(u_eil[:-1] + u_eil[1:])
                    v_avg = 0.5 * (v_eil[:-1] + v_eil[1:])
                    du = u_eil[1:] - u_eil[:-1]
                    dv = v_eil[1:] - v_eil[:-1]
                    esrh_grid[r, c] = -float(np.sum((u_avg - cu) * dv - (v_avg - cv) * du))
                else:
                    esrh_grid[r, c] = 0.0

                mu_el = mu_el_grid[r,c]
                z_top_eff = min(z_top, mu_el) if np.isfinite(mu_el) else z_top
                z_mid = 0.5 * (z_bot + max(z_top_eff, z_bot))

                u_z_bot = np.interp(z_bot, z_s, u_s)
                v_z_bot = np.interp(z_bot, z_s, v_s)
                u_z_mid = np.interp(z_mid, z_s, u_s)
                v_z_mid = np.interp(z_mid, z_s, v_s)

                ebwd_grid[r,c] = float(np.hypot(u_z_mid - u_z_bot, v_z_mid - v_z_bot))
            else:
                esrh_grid[r,c] = 0
                ebwd_grid[r,c] = 0


# Using all the different terms calculated before, set up and solve the significant tornado parameter (STP) equation
cape_term = np.maximum(cape_grid, 0.0) / 1500
lcl_term = np.where(ml_lcl_grid < 1000, 1, np.where(ml_lcl_grid > 2000, 0, (2000 - ml_lcl_grid) / 1000))
esrh_term = np.maximum(esrh_grid, 0) / 150
ebwd_term = np.where(ebwd_grid < 12.5, 0, np.where(ebwd_grid > 30, 1.5, ebwd_grid / 20))
cin_term = np.where(cin_grid > -50, 1, np.where(cin_grid < -200, 0, (200 + cin_grid) / 150))
# STP calculation!
stp_grid = cape_term * lcl_term * esrh_term * ebwd_term * cin_term

# check the values (because my whole grid kept turning up 0)
for name, arr in [
    ("mlCAPE", cape_grid),
    ("mlLCL", ml_lcl_grid),
    ("mlCIN", cin_grid),
    ("ESRH", esrh_grid),
    ("EBWD", ebwd_grid),
    ("STP", stp_grid),
]:
    print(f"{name:7s} -> min: {np.nanmin(arr):8.2f}, max: {np.nanmax(arr):8.2f}")

# Set up the grid to be plotted by assigning colors to corresponding STP values
# 0 = impossible, 0.01-1 = unlikely, 1-3 = possible, 3-5 = higher possibilty, 5+ = highest possibility
stp_bounds = [-1e-6, 0.005, 1, 3, 5, 50]
tier_colors = [
    "#e5e7eb",  # 0: no possibility
    "#93c5fd",  # 0.01-1: unlikely
    "#fde047",  # 1-3: more possible
    "#fb923c",  # 3-5: higher possibility
    "#dc2626",  # 5+: highest possibility
]
tier_labels = [
    "0 (No possibility)",
    "0.01–1 (Unlikely)",
    "1–3 (More possible)",
    "3–5 (Higher possibility)",
    "5+ (Highest possibility)",
]

cmap = ListedColormap(tier_colors)
norm = BoundaryNorm(stp_bounds, cmap.N)

fig, ax = plt.subplots(figsize=(8.2,7.2))
im = ax.imshow(stp_grid, cmap=cmap, norm=norm, origin="lower", aspect="auto")
# plot the three stations
stations = ["Springfield","Topeka", "Norman"]
ax.scatter(known_coords[:,1], known_coords[:,0], c="black", edgecolor="white", s=70, zorder=5, label="Stations")
for name, (r_idx, c_idx) in zip(stations, known_coords):
    # label up and to the right
    dx, dy = 6, 6
    ha, va = "left", "bottom"

    # label to the left of the marker
    if c_idx >= ncols - 2:
        dx, dy = -7, 4
        ha, va = "right", "bottom"

    # label slightly below 
    if r_idx >= nrows - 1:
        dx, dy = 0, -13
        ha, va = "center", "top"

    ax.annotate(
        name,
        (c_idx, r_idx),
        textcoords="offset points",
        xytext=(dx, dy),
        ha=ha,
        va=va,
        color="black",
        fontweight="bold",
        fontsize=9,
        zorder=6,
    )

# add Joplin marker, just for reference
joplin_c, joplin_r = 10, 8
ax.scatter(
    joplin_c,
    joplin_r,
    marker="*",
    c="yellow",
    edgecolor="black",
    linewidth=0.9,
    s=180,
    zorder=6,
    label="Joplin (Reference)",
)
ax.annotate(
    "Joplin",
    (joplin_c, joplin_r),
    textcoords="offset points",
    xytext=(7, -10),
    ha="left",
    va="top",
    color="black",
    fontweight="bold",
    fontsize=9,
    zorder=7,
)

# put tick labels in the middle of the bins
bin_centers = [
    0.5 * (stp_bounds[0] + stp_bounds[1]),
    0.5 * (stp_bounds[1] + stp_bounds[2]),
    0.5 * (stp_bounds[2] + stp_bounds[3]),
    0.5 * (stp_bounds[3] + stp_bounds[4]),
    0.5 * (stp_bounds[4] + stp_bounds[5]),
]
cbar = fig.colorbar(im, ax=ax, ticks=bin_centers, pad=0.03)
cbar.ax.set_yticklabels(tier_labels)
cbar.set_label("Significant Tornado Parameter (STP)")
ax.set_title("Significant Tornado Parameter (STP) for May 22, 2011 at 12Z")
ax.set_xlabel("East-West (each block is 25km)")
ax.set_ylabel("North-South (each block is 25km)")
ax.legend(loc="lower right", framealpha=0.9)
plt.tight_layout()
plt.show()