import numpy as np
import astropy.units as u
from importlib import resources

class SPHEREx(object):
    def __init__(self,field='deep',noise='default',ch_type='mapmaker'):
        self.noise = self.__get_noise(noise)
        self.field = field.lower()
        self.fsky_deep = 200 * (np.pi/180)**2 / (4*np.pi)
        self.fsky_all = 0.7
        self.fsky = self.__get_fsky()

        # spectral resolution and channel binning
        self.band_R = [41,41,41,35,110,130] # spectral resolution per array
        self.chs_per_array = 17
        self.chs_tot = 51
        self.ch_type = ch_type.lower()
        self.ch_path = self.__get_ch_path()
        wl_bins, nu_bins = self.__get_channel_bins()
        self.wl_bins = wl_bins.value
        self.nu_bins = nu_bins.value

        # beam info
        self.reso = 6.2 * u.arcsecond        
        self.beam = (self.reso**2).to(u.sr)

        self.Cl_noise = self.__get_Cl_noise()

    def __get_ch_path(self):
        if self.ch_type == 'prelaunch':
            fn = 'SPHEREx_1sigma_noise.txt'
        else:
            assert self.ch_type == 'mapmaker', 'Unsupported ch_type'
            fn = 'mapmaker_wls.txt'
        return resources.files('daria') / f'instruments/data/SPHEREx/{fn}'

    def __get_fsky(self):
        field = self.field
        if field == 'deep':
            return self.fsky_deep
        elif field == 'all':
            return self.fsky_all
        else:
            assert field in ['deep_n','deep_s'], 'Invalid survey field'
            return self.fsky_deep * 0.5

    def __get_omega_field(self,unit='sr'):
        if unit.lower() == 'sr':
            return self.fsky * 4 * np.pi
        else:
            assert unit.lower() == 'deg2', 'Invalid solid angle unit'
            omega = self.__get_omega_field()
            return omega * (180/np.pi)**2
    
    def __get_noise(self,noise):
        if noise == 'default':
            noise_path = resources.files('daria') / \
                'instruments/data/SPHEREx/SPHEREx_1sigma_noise.txt'
            noise = np.loadtxt(noise_path,skiprows=1)
            return noise
        else:
            return noise

    def __get_channel_bins(self):
        if self.ch_type == 'prelaunch':
            noise_data = self.noise
            wl_bins = noise_data[:,0] * u.um
        else:
            wl_path = self.ch_path
            wl_bins = np.loadtxt(wl_path,skiprows=1,usecols=(1)) * u.um
        nu_bins = wl_bins.to(u.GHz,equivalencies=u.spectral())
        return wl_bins, nu_bins
        
    def __get_Cl_noise(self):
        noise_idx = 1 if self.field == 'all' else 2
        Fnu = self.noise[:,noise_idx] * u.uJy
        Inu = Fnu / self.beam # uJy/sr
        nuInu = Inu * self.nu_bins * u.GHz # GHz uJy / sr
        sigma_noise = nuInu.to(u.nW/u.m**2/u.sr)
        Cl_noise = sigma_noise**2 * self.beam # nW2 m-4 sr-1
        return Cl_noise.value

    def get_wl_edges(self):
        if self.ch_type == 'prelaunch':
            wl_bins = self.wl_bins
            # [band_R[0], band_R[0], ... , band_R[1], ..., band_R[5] 17 x each
            R_bins = np.array([[self.band_R[i]] * self.chs_per_array \
                               for i in range(len(self.band_R))]).flatten()
            dwls = wl_bins / R_bins
            wl_edges = np.array([[wl_bins - (dwls/2)],\
                                 [wl_bins + (dwls/2)]]).T.squeeze(axis=1)
        else:
            wl_path = self.ch_path
            wl_edges = np.loadtxt(wl_path,skiprows=1,usecols=(2,3))            
        return wl_edges
        
    def label(self):
        if self.ch_type == 'mapmaker':
            wls_str = '_mapmaker_wls'
        else:
            wls_str = '' # backwards compatibility
        return f'inst_spherex_{self.field}{wls_str}'
    
class SPHERExCat(object):
    def __init__(self,zerr_type=2):
        self.zerr_type = zerr_type
        self.fsky = 0.7
        self.h = 0.6766

        self.nz_path = self.__get_path('nz')
        self.bias_path = self.__get_path('bias')

        self.dndV = self.__get_quantity('nz')
        self.bias = self.__get_quantity('bias')

    def __get_path(self,quantity):
        path = resources.files('daria') / \
            f'instruments/data/SPHEREx/spherex_public_{quantity}.csv'
        return path
        
    def __get_quantity(self,quantity):
        path = getattr(self,f'{quantity}_path')
        table = np.loadtxt(path,delimiter=',',skiprows=1)
        z_ok = table[:,0]
        z_ok[0] = table[0,1]
        z_ok[-1] = table[-1,2]
        quantity_ok = table[:,self.zerr_type+2]
        if quantity == 'nz':
            quantity_ok *= self.h**3 # provided in (h/Mpc)^3
        return lambda z: np.interp(z,z_ok,quantity_ok,left=0,right=0)

    def get_target_prop(self):
        target_prop = {}
        keys = ['dndV','bias','fsky']
        for key in keys:
            target_prop[key] = getattr(self,key)
        target_prop['label'] = self.label()
        return target_prop

    def label(self):
        return f'spherexcat_zerr{self.zerr_type}'
