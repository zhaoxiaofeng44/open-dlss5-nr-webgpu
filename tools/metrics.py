#!/usr/bin/env python3
"""Image metrics for one test crop: distance to the reference and horizontal-edge anisotropy."""
import sys
import numpy as np
from PIL import Image, ImageFilter

result, x, y, w, h = sys.argv[1], *(int(v) for v in sys.argv[2:6])
box = (x, y, x + w, y + h)
source = Image.open('test-in/nr-off.png').convert('RGB').crop(box)
reference = Image.open('test-in/nr-on.png').convert('RGB').crop(box)
r = Image.open(result).convert('RGB')
a = lambda im: np.asarray(im.convert('L'), dtype=float)
blur = lambda im: np.asarray(im.filter(ImageFilter.GaussianBlur(3)).convert('L'), dtype=float)
print(f"{np.abs(np.asarray(r, float) - np.asarray(reference, float)).mean():.2f} "
      f"{np.abs(blur(r) - blur(reference)).mean():.2f} "
      f"{(lambda g: np.abs(np.diff(g, 2, axis=0)).mean() / np.abs(np.diff(g, 2, axis=1)).mean())(a(r)):.3f} "
      f"{np.abs(np.asarray(r, float) - np.asarray(source, float)).mean():.2f}")
