class FlatCatalog():
    def __init__(self,n_oom=-2,bias=2):
        self.n_oom = n_oom
        self.dndV = lambda z: 10**self.n_oom
        self.bias = lambda z: bias
        self.fsky = 1
        self.label = f'flat_catalog_dndV1e{self.n_oom}_bias{bias}'

    def get_target_prop(self):
        target_prop = {}
        for attr in ['dndV','bias','fsky','label']:
            target_prop[attr] = getattr(self,attr)
        return target_prop
