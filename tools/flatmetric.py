#!/usr/bin/env python3
"""Row-alignment score of a flat-field render: how much more the row means vary than white noise would.

  python3 tools/flatmetric.py image.png   ->  score row col
1.0 means rows look like independent noise; larger means structure tied to row position.
"""
import sys
import numpy as np
from PIL import Image

g = np.asarray(Image.open(sys.argv[1]).convert('L'), dtype=float)
def excess(means, count, total_std):
    trend = np.convolve(means, np.ones(17) / 17, mode='same')
    return means[8:-8] - trend[8:-8], total_std / np.sqrt(count)
row, row_noise = excess(g.mean(1), g.shape[1], g.std())
col, col_noise = excess(g.mean(0), g.shape[0], g.std())
print(f"{row.std() / row_noise:.2f} {col.std() / col_noise:.2f} {g.std():.3f}")
