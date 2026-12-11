#!/usr/bin/env python3
"""Side-by-side (input | result | reference) and the mean distances between them, for one test crop."""
import sys
import numpy as np
from PIL import Image

out, result = sys.argv[1], sys.argv[2]
x, y, w, h = (int(v) for v in sys.argv[3:7])
box = (x, y, x + w, y + h)
source = Image.open('test-in/nr-off.png').convert('RGB').crop(box)
reference = np.asarray(Image.open('test-in/nr-on.png').convert('RGB').crop(box), dtype=float)
result_image = np.asarray(Image.open(result).convert('RGB'), dtype=float)
source_array = np.asarray(source, dtype=float)
for name, a in (('input vs reference', source_array), ('result vs reference', result_image), ('result vs input', result_image)):
    other = result_array = source_array if name == 'result vs input' else reference
    print(f'{name}: mean abs difference {np.abs(a - other).mean():.2f} codes')
def stripes(array):
    """How much the horizontal edge strength depends on the row modulo 4: ~0 for a clean image."""
    gray = array.mean(2)
    edges = np.abs(np.diff(gray, axis=0)).mean(1)
    return edges[:len(edges) // 4 * 4].reshape(-1, 4).mean(0).std()
for name, a in (('input', source_array), ('result', result_image), ('reference', reference)):
    print(f'{name} row-mod-4 stripe score: {stripes(a):.3f}')
sheet = Image.new('RGB', (w * 3, h))
sheet.paste(source, (0, 0)); sheet.paste(Image.fromarray(result_image.astype('uint8')), (w, 0))
sheet.paste(Image.fromarray(reference.astype('uint8')), (2 * w, 0))
sheet.save(out)
