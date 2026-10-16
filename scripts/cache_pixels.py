"""32x32 CLAHE pixels for every radiograph, in exactly the row order of the cached labels."""
import sys, numpy as np
from pathlib import Path
from multiprocessing import Pool
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT/'src'))
from paths import DATA, IMAGES
from dataset_v2 import get_dataloaders_v2, CLAHE
_c = CLAHE()
def load(fn):
    return np.asarray(_c(Image.open(IMAGES/fn).convert('L')).resize((32, 32), Image.BOX), dtype=np.float32) / 255.0
if __name__ == '__main__':
    _, _, dfs = get_dataloaders_v2(batch_size=8, num_workers=0)
    out = DATA/'pixels32'; out.mkdir(exist_ok=True)
    for name, df in zip(['train', 'val', 'test'], dfs):
        with Pool(12) as p: arr = np.stack(p.map(load, df.cxr_filename.tolist(), chunksize=256))
        lab = np.load(DATA/'features_dn121_nograph'/f'{name}_labels.npz')
        assert len(arr) == len(lab['ybin']) and (lab['ybin'][:, 0] == df.slvh.values).all(), 'row order mismatch'
        np.save(out/f'{name}.npy', arr); print(f'  {name}: {arr.shape}, rows aligned with cached labels')
