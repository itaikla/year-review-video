#!/usr/bin/env python3
"""
Year-in-review video maker.

Reads images whose file names contain a date, e.g.
    20260101_174239.jpg          (camera / Samsung / Pixel style)
    IMG-20260506-WA0011.jpg      (WhatsApp style)
    PXL_20260312_101500123.jpg   (any name containing YYYYMMDD)
groups them by month, and renders an MP4 where each month shows its photos
while a 12-segment timeline at the bottom shows progress through the year.

Install:   pip install pillow numpy imageio-ffmpeg
           (optional, for iPhone .heic files: pip install pillow-heif)

Usage:     python year_review_video.py /path/to/photos -o review_2026.mp4
           python year_review_video.py /path/to/photos --year 2026 --photo-seconds 1.5 \
                  --max-per-month 12 --music song.mp3
"""
import argparse
import calendar
import re
import subprocess
import sys
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = "ffmpeg"  # fall back to ffmpeg on PATH

try:  # optional HEIC support
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
AUDIO_EXT = {".mp3", ".m4a", ".wav", ".aac", ".flac", ".ogg"}
# YYYYMMDD with optional separators (- _ .) between parts; month/day validated by regex
DATE_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])")

VIDEO_THEMES = {
    "sunset": {"accent": (255, 138, 76), "bar": (58, 58, 70), "panel": (18, 18, 22), "toolbar": "segmented"},
    "ocean": {"accent": (72, 190, 220), "bar": (38, 78, 105), "panel": (14, 35, 52), "toolbar": "pill"},
    "forest": {"accent": (116, 190, 112), "bar": (48, 78, 57), "panel": (17, 38, 27), "toolbar": "minimal"},
    "berry": {"accent": (232, 112, 170), "bar": (83, 52, 77), "panel": (38, 20, 38), "toolbar": "dots"},
    "midnight": {"accent": (130, 155, 255), "bar": (45, 52, 82), "panel": (12, 16, 38), "toolbar": "progress"},
    "noir": {"accent": (235, 235, 235), "bar": (75, 75, 75), "panel": (20, 20, 20), "toolbar": "segmented"},
}

MONTH_THEMES = {
    1: ("snow", "Winter"),
    2: ("heart", "Love"),
    3: ("sprout", "Spring"),
    4: ("flower", "Bloom"),
    5: ("flower", "Flowers"),
    6: ("sun", "Summer"),
    7: ("beach", "Beach"),
    8: ("waves", "Sunshine"),
    9: ("leaf", "Autumn"),
    10: ("pumpkin", "Halloween"),
    11: ("leaves", "Gratitude"),
    12: ("gift", "Celebration"),
}


# ----------------------------------------------------------------- helpers
def parse_date(name: str):
    for m in DATE_RE.finditer(name):
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            continue
    return None


def expand_music_paths(music_args):
    """Expand song folders and sort all resolved audio files alphabetically."""
    paths = []
    for value in music_args:
        p = Path(value)
        if p.is_dir():
            paths.extend(f for f in p.iterdir()
                         if f.is_file() and f.suffix.lower() in AUDIO_EXT)
        elif p.is_file():
            paths.append(p)
        else:
            raise ValueError(f"Music file or folder not found: {value}")

    if not paths:
        raise ValueError("No supported audio files found")

    unique_paths = sorted(set(paths), key=lambda f: f.name.lower())
    return [str(p) for p in unique_paths]


def collect_images(inputs, recursive):
    files = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            files += [f for f in it if f.suffix.lower() in IMG_EXT]
        elif p.is_file() and p.suffix.lower() in IMG_EXT:
            files.append(p)
    return files


def pick_evenly(items, n):
    if n <= 0 or len(items) <= n:
        return items
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in sorted(set(idx))]


@lru_cache(maxsize=32)
def font(size, bold=False):
    names = (["arialbd.ttf", "DejaVuSans-Bold.ttf", "Helvetica-Bold.ttf", "Arial Bold.ttf"]
             if bold else ["arial.ttf", "DejaVuSans.ttf", "Helvetica.ttf", "Arial.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def text_center(draw, xy, text, fnt, fill, shadow=True):
    x, y = xy
    if shadow:
        draw.text((x + 2, y + 2), text, font=fnt, fill=(0, 0, 0), anchor="mm")
    draw.text((x, y), text, font=fnt, fill=fill, anchor="mm")


# ----------------------------------------------------------------- renderer
class Renderer:
    def __init__(self, W, H, year, theme_name="sunset"):
        theme = VIDEO_THEMES.get(theme_name, VIDEO_THEMES["sunset"])
        self.W, self.H, self.year = W, H, year
        self.accent = theme["accent"]
        self.bar_bg = theme["bar"]
        self.panel = theme["panel"]
        self.toolbar = theme["toolbar"]
        self.tl_h = int(H * 0.14)            # timeline strip height
        self.Hp = H - self.tl_h              # photo area height
        self.s = H / 1080                    # scale factor for sizes

    # cached (blurred background, fitted foreground) for a photo
    @lru_cache(maxsize=6)
    def load(self, path):
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        bg = ImageOps.fit(im, (self.W, self.Hp), Image.BILINEAR)
        bg = bg.filter(ImageFilter.GaussianBlur(35 * self.s))
        bg = Image.blend(bg, Image.new("RGB", bg.size, (0, 0, 0)), 0.45)
        m = int(40 * self.s)
        fg = ImageOps.contain(im, (self.W - 2 * m, self.Hp - 2 * m), Image.LANCZOS)
        return bg, fg

    def photo_frame(self, item, t):
        bg, fg = self.load(str(item["path"]))
        img = bg.copy()
        z = 1.0 + 0.05 * t                                   # slow zoom-in
        w, h = int(fg.width * z), int(fg.height * z)
        scaled = fg.resize((w, h), Image.BILINEAR)
        x, y = (self.W - w) // 2, (self.Hp - h) // 2
        img.paste(scaled, (x, y))
        d = ImageDraw.Draw(img)
        label = f"{item['date'].day} {calendar.month_name[item['date'].month]} {item['date'].year}"
        d.text((int(40 * self.s) + 2, self.Hp - int(40 * self.s) + 2), label,
               font=font(int(34 * self.s), True), fill=(0, 0, 0), anchor="ld")
        d.text((int(40 * self.s), self.Hp - int(40 * self.s)), label,
               font=font(int(34 * self.s), True), fill=(255, 255, 255), anchor="ld")
        return img

    def card_frame(self, item, t):
        bg, _ = self.load(str(item["bg"]))
        img = Image.blend(bg, Image.new("RGB", bg.size, (0, 0, 0)), 0.35)
        d = ImageDraw.Draw(img)
        cx, cy = self.W // 2, self.Hp // 2
        k = 1.0 + 0.04 * t
        text_center(d, (cx, cy - int(105 * self.s)), item["title"],
                    font(int(150 * self.s * k), True), (255, 255, 255))

        if item.get("emoji"):
            cy_picture = cy + int(40 * self.s)
            self.draw_month_picture(d, cx, cy_picture, item["emoji"])
        if item.get("subtitle"):
            text_center(d, (cx, cy + int(130 * self.s)), item["subtitle"],
                        font(int(48 * self.s), False), self.accent)
        return img

    def content(self, item, t):
        return self.photo_frame(item, t) if item["kind"] == "photo" else self.card_frame(item, t)

    def timeline(self, canvas, pos, has_photos):
        d = ImageDraw.Draw(canvas)
        W, H, s = self.W, self.H, self.s
        y0 = self.Hp
        d.rectangle([0, y0, W, H], fill=self.panel)
        margin, gap = int(W * 0.05), int(8 * s)
        seg_w = (W - 2 * margin - 11 * gap) / 12
        bar_y, bar_h = y0 + int(self.tl_h * 0.28), int(self.tl_h * 0.16)
        cur = min(int(pos), 11)

        for m in range(12):
            x0 = margin + m * (seg_w + gap)
            r = bar_h // 2
            frac = max(0.0, min(1.0, pos - m))
            is_cur = m == cur

            if self.toolbar == "minimal":
                d.line((x0, bar_y + bar_h // 2, x0 + seg_w, bar_y + bar_h // 2),
                       fill=self.bar_bg, width=max(3, int(6 * s)))
                if frac > 0:
                    d.line((x0, bar_y + bar_h // 2, x0 + frac * seg_w, bar_y + bar_h // 2),
                           fill=self.accent, width=max(4, int(8 * s)))
            elif self.toolbar == "dots":
                d.ellipse((x0 + seg_w / 2 - r, bar_y + bar_h / 2 - r,
                           x0 + seg_w / 2 + r, bar_y + bar_h / 2 + r),
                          fill=self.accent if frac > 0 or is_cur else self.bar_bg)
            elif self.toolbar == "progress":
                d.rectangle((x0, bar_y, x0 + seg_w, bar_y + bar_h), fill=self.bar_bg)
                if frac > 0:
                    d.rectangle((x0, bar_y, x0 + frac * seg_w, bar_y + bar_h), fill=self.accent)
            else:
                radius = r if self.toolbar == "pill" else int(3 * s)
                d.rounded_rectangle((x0, bar_y, x0 + seg_w, bar_y + bar_h), radius=radius,
                                    fill=self.bar_bg)
                if frac > 0:
                    d.rounded_rectangle((x0, bar_y, x0 + max(frac * seg_w, 1), bar_y + bar_h),
                                        radius=radius, fill=self.accent)

            col = (255, 255, 255) if is_cur else ((190, 190, 200) if has_photos[m] else (95, 95, 105))
            d.text((x0 + seg_w / 2, bar_y + bar_h + int(22 * s)),
                   calendar.month_abbr[m + 1].upper(),
                   font=font(int((28 if is_cur else 24) * s), is_cur), fill=col, anchor="mm")

        mi = min(int(pos), 11)
        mx = margin + mi * (seg_w + gap) + (pos - mi) * seg_w
        rr = int(bar_h * 0.9)
        d.ellipse((mx - rr, bar_y + bar_h / 2 - rr, mx + rr, bar_y + bar_h / 2 + rr),
                  fill=(255, 255, 255), outline=self.accent, width=max(2, int(3 * s)))
        return canvas

    def frame(self, item, t, other=None, alpha=0.0, has_photos=None):
        img = self.content(item, t)
        if other is not None and alpha > 0:
            img = Image.blend(img, self.content(other, 0.0), alpha)
        canvas = Image.new("RGB", (self.W, self.H), self.panel)
        canvas.paste(img, (0, 0))
        pos = item["pos"] + item.get("span", 0.0) * t
        return self.timeline(canvas, pos, has_photos)

    def draw_month_picture(self, d, cx, cy, theme):
        s = self.s
        c = self.accent
        r = int(72 * s)

        if theme == "snow":
            d.ellipse((cx-r//2, cy-r//2, cx+r//2, cy+r//2), fill=(220, 244, 255), outline=(255,255,255), width=max(2,int(4*s)))
            for dx, dy in ((0,-r), (0,r), (-r,0), (r,0), (-r//2,-r//2), (r//2,r//2), (-r//2,r//2), (r//2,-r//2)):
                d.line((cx,cy,cx+dx,cy+dy), fill=(255,255,255), width=max(3,int(6*s)))
        elif theme == "heart":
            d.ellipse((cx-int(55*s),cy-int(45*s),cx-int(5*s),cy+int(5*s)), fill=c)
            d.ellipse((cx+int(5*s),cy-int(45*s),cx+int(55*s),cy+int(5*s)), fill=c)
            d.polygon(((cx-int(54*s),cy-int(15*s)),(cx,cy+r),(cx+int(54*s),cy-int(15*s))), fill=c)
        elif theme in ("sprout", "leaves"):
            d.rectangle((cx-int(8*s),cy-int(10*s),cx+int(8*s),cy+int(65*s)), fill=(70,170,100))
            d.ellipse((cx-int(65*s),cy-int(55*s),cx-int(5*s),cy+int(5*s)), fill=(90,190,110))
            d.ellipse((cx+int(5*s),cy-int(70*s),cx+int(65*s),cy-int(10*s)), fill=(120,210,130))
        elif theme == "flower":
            for angle in (0,72,144,216,288):
                x = cx + int(r*0.58*np.cos(np.radians(angle)))
                y = cy + int(r*0.58*np.sin(np.radians(angle)))
                d.ellipse((x-int(28*s),y-int(28*s),x+int(28*s),y+int(28*s)), fill=(255,170,190))
            d.ellipse((cx-int(22*s),cy-int(22*s),cx+int(22*s),cy+int(22*s)), fill=(255,210,70))
        elif theme == "sun":
            d.ellipse((cx-int(48*s),cy-int(48*s),cx+int(48*s),cy+int(48*s)), fill=(255,205,80))
            for angle in range(0,360,45):
                x1=cx+int(70*s*np.cos(np.radians(angle))); y1=cy+int(70*s*np.sin(np.radians(angle)))
                x2=cx+int(95*s*np.cos(np.radians(angle))); y2=cy+int(95*s*np.sin(np.radians(angle)))
                d.line((x1,y1,x2,y2), fill=(255,205,80), width=max(4,int(8*s)))
        elif theme == "beach":
            d.ellipse((cx-int(48*s),cy-int(60*s),cx+int(48*s),cy+int(36*s)), fill=(255,205,80))
            d.arc((cx-int(80*s),cy-int(25*s),cx+int(80*s),cy+int(75*s)), 180,360,fill=(70,180,220),width=max(5,int(10*s)))
            d.rectangle((cx-int(72*s),cy+int(55*s),cx+int(72*s),cy+int(75*s)), fill=(245,205,120))
        elif theme == "waves":
            for y in (cy-int(30*s), cy, cy+int(30*s)):
                d.arc((cx-int(70*s),y-int(25*s),cx+int(5*s),y+int(25*s)), 270,90,fill=(100,190,245),width=max(5,int(10*s)))
                d.arc((cx-int(5*s),y-int(25*s),cx+int(70*s),y+int(25*s)), 90,270,fill=(100,190,245),width=max(5,int(10*s)))
        elif theme == "leaf":
            d.ellipse((cx-int(55*s),cy-int(55*s),cx+int(55*s),cy+int(55*s)), fill=(210,115,55))
            d.line((cx-int(55*s),cy+int(55*s),cx+int(55*s),cy-int(55*s)), fill=(120,70,40), width=max(3,int(6*s)))
        elif theme == "pumpkin":
            d.ellipse((cx-int(70*s),cy-int(45*s),cx+int(70*s),cy+int(55*s)), fill=(255,145,45), outline=(230,100,25), width=max(3,int(5*s)))
            d.rectangle((cx-int(8*s),cy-int(70*s),cx+int(12*s),cy-int(40*s)), fill=(90,150,70))
        elif theme == "gift":
            d.rectangle((cx-int(65*s),cy-int(35*s),cx+int(65*s),cy+int(65*s)), fill=(220,70,90))
            d.rectangle((cx-int(10*s),cy-int(35*s),cx+int(10*s),cy+int(65*s)), fill=(255,210,100))
            d.rectangle((cx-int(75*s),cy-int(55*s),cx+int(75*s),cy-int(25*s)), fill=(240,90,110))


# ----------------------------------------------------------------- main
def build_items(by_month, year, args, total):
    items = []
    first = next(m for m in range(1, 13) if by_month.get(m))
    first_photo = by_month[first][0][1]
    items.append(dict(kind="card", title=f"{year}", subtitle="Year in Review",
                      bg=first_photo, dur=args.card_seconds + 0.7, pos=0.0, span=0.0))
    for m in range(1, 13):
        photos = by_month.get(m)
        if not photos:
            continue
        n = len(photos)
        emoji, theme = MONTH_THEMES[m]
        items.append(dict(kind="card", title=calendar.month_name[m],
                          subtitle=theme, emoji=emoji,
                          bg=photos[0][1], dur=args.card_seconds, pos=float(m - 1), span=0.0))
        for i, (d, p) in enumerate(photos):
            items.append(dict(kind="photo", path=p, date=d, dur=args.photo_seconds,
                              pos=(m - 1) + i / n, span=1.0 / n))
    last = by_month[max(by_month)][-1][1]
    items.append(dict(kind="card", title=f"That's {year}!", subtitle="Thanks for watching",
                      bg=last, dur=args.card_seconds + 1.0, pos=12.0, span=0.0))
    return items


def next_available_output(output):
    """Return output unchanged if free, otherwise append -2, -3, ... before its suffix."""
    path = Path(output)
    if not path.exists():
        return str(path)

    index = 2
    while True:
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        if not candidate.exists():
            return str(candidate)
        index += 1


def detect_leading_silence(path, noise_db=-40.0, minimum_seconds=0.5):
    """Return seconds of leading silence, or 0 when the track starts with sound."""
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostats", "-i", str(path),
         "-af", f"silencedetect=noise={noise_db}dB:d={minimum_seconds:.2f}",
         "-f", "null", "-"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    silence_start = None
    for line in result.stderr.splitlines():
        start_match = re.search(r"silence_start:\s*(-?[0-9]+(?:\.[0-9]+)?)", line)
        end_match = re.search(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if start_match:
            silence_start = float(start_match.group(1))
        elif end_match and silence_start is not None:
            silence_end = float(end_match.group(1))
            if silence_start <= 0.05:
                return silence_end
            silence_start = None
    return 0.0


def detect_trailing_silence(path, noise_db=-40.0, minimum_seconds=0.5):
    """Return seconds of silence at the end of a track, or 0 when no tail is silent."""
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-nostats", "-i", str(path),
         "-af", f"silencedetect=noise={noise_db}dB:d={minimum_seconds:.2f}",
         "-f", "null", "-"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    duration = None
    duration_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if duration_match:
        duration = int(duration_match.group(1)) * 3600 + int(duration_match.group(2)) * 60 + float(duration_match.group(3))

    segments = []
    silence_start = None
    for line in result.stderr.splitlines():
        start_match = re.search(r"silence_start:\s*(-?[0-9]+(?:\.[0-9]+)?)", line)
        end_match = re.search(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if start_match:
            silence_start = float(start_match.group(1))
        elif end_match and silence_start is not None:
            silence_end = float(end_match.group(1))
            segments.append((silence_start, silence_end))
            silence_start = None

    if not segments:
        return 0.0

    start, end = segments[-1]
    if duration is not None and end < duration - 1.0:
        return 0.0
    return max(0.0, end - start)


def get_audio_duration(path):
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-i", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        return 0.0
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))


def main():
    ap = argparse.ArgumentParser(description="Create a year-in-review video from dated photos.")
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("-o", "--output", default=None, help="output MP4 (default: outputs/year_review.mp4)")
    ap.add_argument("--year", type=int, default=2026, help="only use photos from this year")
    ap.add_argument("-r", "--recursive", action="store_true", help="search folders recursively")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--photo-seconds", type=float, default=3.0)
    ap.add_argument("--card-seconds", type=float, default=2.1, help="month title card length")
    ap.add_argument("--fade-seconds", type=float, default=0.5, help="cross-fade length")
    ap.add_argument("--max-per-month", type=int, default=0, help="0 = use all photos")
    ap.add_argument("--music", nargs="+", help="one or more songs, or a songs folder")
    ap.add_argument("--no-trim-leading-silence", action="store_false", dest="trim_leading_silence",
                    help="keep the beginning of each song unchanged")
    ap.set_defaults(trim_leading_silence=True)
    ap.add_argument("--silence-threshold", type=float, default=-40.0,
                    help="audio level in dB that counts as silence (default: -40)")
    ap.add_argument("--silence-minimum", type=float, default=0.5,
                    help="minimum initial silence duration in seconds (default: 0.5)")
    ap.add_argument("--theme", choices=VIDEO_THEMES.keys(), default="sunset", help="visual theme for the video")
    args = ap.parse_args()

    if args.music:
        try:
            args.music = expand_music_paths(args.music)
        except ValueError as exc:
            ap.error(str(exc))

    leading_silence = {}
    trailing_silence = {}
    if args.music and args.trim_leading_silence:
        for music_path in args.music:
            trim = detect_leading_silence(
                music_path,
                noise_db=args.silence_threshold,
                minimum_seconds=args.silence_minimum,
            )
            leading_silence[music_path] = trim
            if trim > 0:
                print(f"  Trimmed leading silence: {Path(music_path).name} ({trim:.2f}s)")

            trailing = detect_trailing_silence(
                music_path,
                noise_db=args.silence_threshold,
                minimum_seconds=args.silence_minimum,
            )
            trailing_silence[music_path] = trailing
            if trailing > 0:
                print(f"  Trimmed trailing silence: {Path(music_path).name} ({trailing:.2f}s)")

    if args.output is None:
        output_dir = Path(__file__).resolve().parent / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        args.output = str(output_dir / "year_review.mp4")
    else:
        args.output = str(args.output)

    args.output = next_available_output(args.output)

    # apply selected theme
    theme = VIDEO_THEMES[args.theme]
    _ = theme

    # 1) collect + date the images
    by_month, skipped = {}, []
    for f in collect_images(args.inputs, args.recursive):
        d = parse_date(f.name)
        if d is None or d.year != args.year:
            skipped.append(f.name)
            continue
        by_month.setdefault(d.month, []).append((d, f))
    if not by_month:
        sys.exit(f"No images with a {args.year} date in the file name were found.")
    for m in by_month:
        by_month[m].sort(key=lambda x: (x[0], x[1].name))
        by_month[m] = pick_evenly(by_month[m], args.max_per_month)

    total = sum(len(v) for v in by_month.values())
    print(f"Using {total} photos ({len(skipped)} skipped: no/other-year date in name)")
    for m in sorted(by_month):
        print(f"  {calendar.month_name[m]:<10} {len(by_month[m])}")

    # 2) timeline of items
    items = build_items(by_month, args.year, args, total)
    has_photos = [bool(by_month.get(m)) for m in range(1, 13)]
    fps = args.fps
    nfade = int(args.fade_seconds * fps)
    total_frames = sum(int(it["dur"] * fps) for it in items)
    duration = total_frames / fps
    print(f"Video length ≈ {duration:.1f}s  ({total_frames} frames)")

    # 3) start ffmpeg, pipe raw frames
    W, H = args.width - args.width % 2, args.height - args.height % 2
    cmd = [FFMPEG, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    if args.music:
        if len(args.music) == 1:
            cmd += ["-i", args.music[0]]
        else:
            for music_path in args.music:
                cmd += ["-i", music_path]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium"]
    if args.music:
        fade_start = max(duration - 2, 0)
        if len(args.music) == 1:
            music_path = args.music[0]
            lead = leading_silence.get(music_path, 0.0)
            tail = trailing_silence.get(music_path, 0.0)
            track_duration = get_audio_duration(music_path)
            content_end = max(lead + 0.1, track_duration - tail)
            filter_parts = (
                f"[1:a:0]atrim=start={lead:.3f}:end={content_end:.3f},"
                "asetpts=PTS-STARTPTS,aresample=48000,"
                "aformat=sample_rates=48000:channel_layouts=stereo,"
                "aloop=loop=-1:size=2147483647,"
                f"apad=whole_dur={duration:.2f},atrim=duration={duration:.2f},"
                f"afade=t=out:st={fade_start:.2f}:d=2[out]"
            )
            cmd += ["-filter_complex", filter_parts,
                    "-map", "0:v:0", "-map", "[out]",
                    "-c:a", "aac", "-b:a", "192k",
                    "-t", f"{duration:.2f}"]
        else:
            filter_parts = []
            for i in range(1, len(args.music) + 1):
                music_path = args.music[i - 1]
                lead = leading_silence.get(music_path, 0.0)
                tail = trailing_silence.get(music_path, 0.0)
                track_duration = get_audio_duration(music_path)
                content_end = max(lead + 0.1, track_duration - tail)
                filter_parts.append(
                    f"[{i}:a:0]atrim=start={lead:.3f}:end={content_end:.3f},"
                    "asetpts=PTS-STARTPTS,aresample=48000,"
                    f"aformat=sample_rates=48000:channel_layouts=stereo[a{i}]"
                )
            concat_inputs = "".join(f"[a{i}]" for i in range(1, len(args.music) + 1))
            filter_parts.append(
                f"{concat_inputs}concat=n={len(args.music)}:v=0:a=1[a];"
                f"[a]apad=whole_dur={duration:.2f},"
                f"atrim=duration={duration:.2f},"
                f"afade=t=out:st={fade_start:.2f}:d=2[out]"
            )
            cmd += ["-filter_complex", ";".join(filter_parts),
                    "-map", "0:v:0", "-map", "[out]",
                    "-c:a", "aac", "-b:a", "192k",
                    "-t", f"{duration:.2f}"]
    cmd += [args.output]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    R = Renderer(W, H, args.year, args.theme)
    done = 0
    try:
        for i, it in enumerate(items):
            n = int(it["dur"] * fps)
            nxt = items[i + 1] if i + 1 < len(items) else None
            for k in range(n):
                t = k / max(n - 1, 1)
                other, alpha = None, 0.0
                if nxt is not None and k >= n - nfade and nfade > 0:
                    other, alpha = nxt, (k - (n - nfade) + 1) / (nfade + 1)
                frame = R.frame(it, t, other, alpha, has_photos)
                proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
                done += 1
            print(f"\rRendering {done / total_frames:5.1%}", end="", flush=True)
    except BrokenPipeError:
        print("\nffmpeg closed unexpectedly - check the error above.")
    finally:
        proc.stdin.close()
        proc.wait()
    print(f"\nDone -> {args.output}")


if __name__ == "__main__":
    main()

