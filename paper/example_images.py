"""Verify the full, original simulator frames used in Figure 1."""
import hashlib
from itertools import islice
from pathlib import Path
import sys
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'transfer'))
from confirm import designs, sample, SEED
from transport import read, ROOT

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    data=sample(*next(islice(designs(128,SEED),4,5)))
    digest=hashlib.sha256(b''.join(x.tobytes() for x in data)).hexdigest()
    assert digest==read(ROOT/'confirmed/scene_hashes.csv')[4]['digest']
    for i in [0,3,9]:
        with Image.open(HERE/'figures'/f'target-{i}.png') as im:
            assert np.array_equal(np.asarray(im),data[3][i])
    print("Verified the three full images in Figure 1.")
