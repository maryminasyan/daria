import numpy as np
import copy, os
from ..utils.line_info import line_rwaves

def set_slope_sfr(obj,slope_lo_sfr,slope_hi_sfr):
    ''' There is no real distinction between slope_lo_sfr and slope_hi_sfr,
    which can lead to bimodality when running inference. Assert that
    slope_lo_sfr <= slope_hi_sfr, so that the model can distinguish between
    the two at the level of inference. This is just a matter of bookkeeping
    and will not affect any computations. '''
    slope_arr = np.array([slope_lo_sfr,slope_hi_sfr])
    obj.slope_lo_sfr = np.min(slope_arr)
    obj.slope_hi_sfr = np.max(slope_arr)
    
def set_attrs(obj,default_dict,overwrite=False,**kwargs):
    """
    Set attributes for some object `obj`.

    Parameters
    ----------
    obj : Python class instance
        Class to which you want to assign attributes
    default_dict : dictionary
        Default values for all the attributes you're setting.
    overwrite : bool
        If `obj` already has some value for an attribute defined as an item in
        `default_dict`, overwrite the value in `obj` with the value in
        `default_dict`. If False, only assign `default_dict` items if they
        are not already attributes of `obj`. Defaults to False.
    **kwargs : dictionary of keyword arguments
        Keyword arguments you want to set as attributes of `obj`. Can also
        use to redefine attributes of kwargs; see `overwrite` above for what
        happens to attributes that are already defined in `obj` but not
        in `kwargs`.
    """
    default_keys = default_dict.keys()
    given_keys = kwargs.keys()

    # Set relevant provided attrs
    for given_key in given_keys:
        if given_key in default_keys:
            setattr(obj,given_key,kwargs[given_key])

    # Set relevant unprovided attrs
    for default_key in default_keys:
        do_overwrite = overwrite and (default_key not in given_keys)
        if do_overwrite or not hasattr(obj,default_key):
            setattr(obj,default_key,default_dict[default_key])
    
def get_mlim(mlim):
    """
    Get integration bound corresponding to `mlim`, the LOG10 halo mass
    corresponding to the limiting magnitude of a population of target galaxies.

    If `mlim` is None, integrate to arbitrarily small halo masses (really, the
    limit defined upon initialization of `hmf`). If `mlim` is not None, it
    means we're computing the cross-shot term, i.e., we only want to know the
    emissivity from the target galaxies.
    """
    if mlim is None:
        return -np.inf
    else:
        return mlim

def get_mask(mask):
    """
    Get integration bound corresponding to `mask`, the LOG10 halo mass
    corresponding to the masking depth.

    If `mask=None`, assume no mask, in which case integrate to arbitrarily
    large halo masses (really, the upper limit defined upon init of `hmf`).
    """
    if mask is None:
        return np.inf
    else:
        return mask

def get_metal_line_model(metal_line_model):
    """
    Get `metal_line_model` per user input. This prevents any potential
    downstream issues.
    """
    if not metal_line_model:
        return False
    else:
        if isinstance(metal_line_model,str):
            lower = metal_line_model.lower()
            # names could use some workshopping?
            assert lower in ['l_sfr','indep_pow','o3_dep_n2'],\
                'Unsupported metal line model'
            return lower
        else:
            return 'l_sfr'

def get_default_dict(metal_line_model):
    """
    Get dictionary of default values for parameters corresponding to the
    user-selected metal line model. Note that the `'l_sfr'` model has no
    further parametrization, hence no default parameters assigned here.
    """
    default_dict = {}

    if metal_line_model == 'indep_pow': # roughly tuned to LFs?
        default_dict['N2_norm'] = -0.4
        default_dict['N2_slope'] = 0
        default_dict['O3_norm'] = -0.175
        default_dict['O3_slope'] = 0.125
    elif metal_line_model == 'o3_dep_n2': # tune?
        default_dict['N2_norm'] = -1.5
        default_dict['N2_slope'] = 0.5
        default_dict['O3_const'] = 1.1
        default_dict['O3_num'] = 0.61
        default_dict['O3_denom'] = 0.08

    return default_dict

def get_metal_line_model_keys(metal_line_model):
    default_dict = get_default_dict(metal_line_model)
    return default_dict.keys()

def get_metal_line_kwargs(obj,metal_line_model):
    kwargs = {}
    keys = get_metal_line_model_keys(metal_line_model)
    for key in keys:
        kwargs[key] = getattr(obj,key)
    return kwargs

def correct_zbin(zbin,do_corr=True):
    zbin_out = copy.deepcopy(zbin)
    if do_corr and np.all(zbin < 0):
        zbin_out = np.array([0,0])
        z_cen = 0
    elif do_corr and np.any(zbin < 0):
        zbin_out[np.where(zbin < 0)[0]] = 0
        z_cen = np.max([np.mean(zbin),0]) # no negative z_cen
    else:
        z_cen = np.mean(zbin_out)
    return zbin_out, z_cen

def get_channel_zbin(channel,line,do_corr=True):
    z_edges = channel * 1e4 / line_rwaves[line] - 1
    single_bin = z_edges.shape == (2,)
    if single_bin:
        z_edges_use = np.array([z_edges])
    else:
        z_edges_use = z_edges
    zbins_out = np.zeros(z_edges_use.shape)
    z_cen_out = np.zeros(len(z_edges_use))
    for i in range(len(z_cen_out)):
        z_e, z_c = correct_zbin(z_edges_use[i],do_corr=do_corr)
        zbins_out[i] = z_e
        z_cen_out[i] = z_c
    if single_bin:
        zbins_out = zbins_out.flatten()
    return zbins_out, z_cen_out

def get_target_prop_label(target_prop):
    if target_prop is None:
        return 'no_cat'
    else:
        return target_prop['label']

def get_metal_label(obj):
    model = copy.deepcopy(obj.metal_line_model)
    label = f'metals_{model}'
    if model == 'l_sfr':
        return label
    else:
        default_dict = get_default_dict(model)
        keys = default_dict.keys()
        for key in keys:
            attr = getattr(obj,key)
            label = os.path.join(label,f'{key}{attr:.3f}')
        return label
            
def get_rturn_label(rturn):
    rturn_str = 'flat' if rturn == np.inf else f'{rturn:.3f}'
    return f'rturn_{rturn_str}'

def get_conti_mask_label(obj):
    conti = getattr(obj,'continuum_model',None)
    if conti is None:
        conti_label = 'no_conti'
        mask_label = f'mlim{obj.mlim:.3f}_mask{obj.mask:.3f}'
    else:
        conti_label = 'helgason' # presumably
        mask_label = f'mask_mag{obj.mask_mag:.2f}_wl{obj.mask_wl:.3f}'
    return conti_label, mask_label

def get_sfr_slope_label(slope_lo,slope_hi):
    return f'sfr_slope_a{slope_lo:.3f}_b{slope_hi:.3f}'

def get_sfr_ext_label(ext_a,ext_b):
    return f'sfr_ext_a{ext_a:.3f}_b{ext_b:.3f}'

def get_lines(line):
    if line == 'HaNII':
        return ['Ha','NII']
    elif line == 'HbOIII':
        return ['Hb','OIII_5007','OIII_4959']
    else:
        return line
