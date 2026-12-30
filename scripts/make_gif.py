"""mp4 -> small looping GIF: make_gif.py IN.mp4 OUT.gif [speed-up] [width]"""
import sys
import av
from PIL import Image
src, dst = sys.argv[1:3]; speed = float(sys.argv[3]) if len(sys.argv) > 3 else 2; w = int(sys.argv[4]) if len(sys.argv) > 4 else 640
fps = 12.5; step = 25 * speed / fps; fr = [f.to_image() for f in av.open(src).decode(video=0)]
pick = [fr[int(i * step)] for i in range(int(len(fr) / step))]; h = round(w * fr[0].height / fr[0].width)
pick = [f.resize((w, h), Image.LANCZOS) for f in pick]
sheet = Image.new("RGB", (w, h * 3)); [sheet.paste(pick[k], (0, i * h)) for i, k in enumerate((0, len(pick) // 2, len(pick) - 1))]
pal = sheet.quantize(96, dither=Image.Dither.NONE)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in pick]
q[0].save(dst, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True); print(dst, len(q), "frames")
