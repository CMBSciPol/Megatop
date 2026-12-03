import sys
import numpy as np
import healpy as hp
from megatop import Config, DataManager

config = Config.load_yaml(sys.argv[1])
manager = DataManager(config)

nc = np.load(manager.path_to_pixel_noisecov)
nh = hp.read_map(manager.path_to_common_nhits_map("SO-SAT"))
bm = hp.read_map(manager.path_to_binary_mask("SO-SAT")) == 1

for i in range(6):
    v = nc[i, 1, bm]
    r1 = v.std() / v.mean()
    r2 = (v * nh[bm]).std() / (v * nh[bm]).mean()
    print(f"canal {config.frequencies[i]:>3} GHz : std/mean(var) = {r1:.3f}   std/mean(var*nhits) = {r2:.3f}")
