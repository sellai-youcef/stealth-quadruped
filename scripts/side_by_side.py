"""Two clips next to each other, with a title above each: side_by_side.py A.mp4 "title A" B.mp4 "title B" OUT.gif|OUT.mp4 [speed-up] [width of each]
The shorter clip waits on its last picture."""
import sys
import av
from PIL import Image, ImageDraw, ImageFont
a, ta, b, tb, dst = sys.argv[1:6]; speed = float(sys.argv[6]) if len(sys.argv) > 6 else 2; w = int(sys.argv[7]) if len(sys.argv) > 7 else 480
fps, bar, gap = 12.5, 38, 10; step = 25 * speed / fps
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", round(w / 27))
clips = [[f.to_image() for f in av.open(x).decode(video=0)] for x in (a, b)]
h = round(w * clips[0][0].height / clips[0][0].width); n = int(max(map(len, clips)) / step); out = []
for i in range(n):
    im = Image.new("RGB", (2 * w + gap, h + bar), "white"); dr = ImageDraw.Draw(im)
    for k, (c, t) in enumerate(zip(clips, (ta, tb))):
        im.paste(c[min(int(i * step), len(c) - 1)].resize((w, h), Image.LANCZOS), (k * (w + gap), bar)); dr.text((k * (w + gap) + 6, 9), t, font=font, fill=(30, 30, 35))
    out.append(im)
if dst.endswith(".gif"):
    sheet = Image.new("RGB", (out[0].width, out[0].height * 3)); [sheet.paste(out[k], (0, j * out[0].height)) for j, k in enumerate((0, n // 2, n - 1))]
    pal = sheet.quantize(96, dither=Image.Dither.NONE); q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in out]
    q[0].save(dst, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True)
else:
    W, H = out[0].width // 2 * 2, out[0].height // 2 * 2; v = av.open(dst, "w"); st = v.add_stream("libx264", rate=25); st.width, st.height, st.pix_fmt = W, H, "yuv420p"; st.options = {"crf": "20"}
    for f in out: [v.mux(st.encode(av.VideoFrame.from_image(f.crop((0, 0, W, H))))) for _ in range(2)]
    v.mux(st.encode()); v.close()
print(dst, n, "frames")
