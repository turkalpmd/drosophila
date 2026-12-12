#!/usr/bin/env python3
"""
The radiograph drawn in Fig. 4a and in the graphical abstract.

Study radiographs (CheXchoNet) are under a PhysioNet data use agreement and are not reproduced in the paper. The
figures show a public-domain radiograph with an enlarged heart instead (CDC Public Health Image Library, image 6241;
see assets/illustrative_radiograph/SOURCE.md). It is not part of the study data and is never given to a model: every
other panel of Fig. 4 is computed from the study patient's own radiograph.
"""
from pathlib import Path

import numpy as np
from PIL import Image

FILE = Path(__file__).resolve().parent.parent / 'assets' / 'illustrative_radiograph' / 'phil_6241.png'
CREDIT = 'CDC Public Health Image Library, image 6241 (public domain)'


def load(size=224, equalise=False):
    """Grey levels, central square, size x size pixels; equalise applies the contrast equalisation of the study images."""
    im = Image.open(FILE).convert('L'); w, h = im.size; s = min(w, h); x, y = (w - s) // 2, (h - s) // 2
    im = im.crop((x, y, x + s, y + s)).resize((size, size), Image.LANCZOS)
    if equalise:
        import cv2
        im = Image.fromarray(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(np.asarray(im, dtype=np.uint8)))
    return np.asarray(im)
