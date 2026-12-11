#!/bin/sh
# Convert the weight file, render the demo image at full size and one face crop, then report the distances and
# write the comparison sheets. Run from the repository root.
set -e
cd "$(dirname "$0")/.."

python3 tools/convert_open_dlss5.py --out models/nr-hf

node tools/imgtest.mjs models/nr-hf test-out/demo-full.png w=2048 h=1152
python3 tools/metrics.py test-out/demo-full.png 0 0 2048 1152

node tools/imgtest.mjs models/nr-hf test-out/demo-face.png w=512 h=512 x=768 y=320
python3 tools/metrics.py test-out/demo-face.png 768 320 512 512

python3 tools/compare.py test-out/demo-face-compare.png test-out/demo-face.png 768 320 512 512
python3 -c "
from PIL import Image
w, h = 1024, 576
images = [Image.open(p).convert('RGB') for p in ('test-in/nr-off.png', 'test-out/demo-full.png', 'test-in/nr-on.png')]
sheet = Image.new('RGB', (w * 3, h))
for i, image in enumerate(images): sheet.paste(image.resize((w, h), Image.LANCZOS), (w * i, 0))
sheet.save('test-out/demo-full-compare.png')
sheet = Image.new('RGB', (1536, 512))
for i, p in enumerate(('test-in/nr-off.png', 'test-out/demo-face.png', 'test-in/nr-on.png')):
    image = Image.open(p).convert('RGB')
    sheet.paste(image.crop((768, 320, 1280, 832)) if i != 1 else image, (512 * i, 0))
sheet.save('test-out/demo-face-sheet.png')
"
echo "done: test-out/demo-full.png, demo-face.png, demo-full-compare.png, demo-face-compare.png"
