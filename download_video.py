#!/usr/bin/env python3
"""Download a YouTube video at the highest available quality, optionally upscale it.

Usage:
    python download_video.py URL
    python download_video.py URL --upscale 2          # ffmpeg Lanczos 2x + sharpen
    python download_video.py URL --upscale 4 --ai     # Real-ESRGAN (needs realesrgan-ncnn-vulkan)
    python download_video.py URL --cookies-from-browser chrome   # if YouTube asks "confirm you're not a bot"
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yt_dlp

OUT_DIR = Path(__file__).parent / "videos"


def download(url: str, cookies_browser: str | None, cookies_file: str | None) -> Path:
    OUT_DIR.mkdir(exist_ok=True)
    opts = {
        # Best video stream (any codec, highest resolution/fps/bitrate) + best audio, merged.
        "format": "bestvideo*+bestaudio/best",
        "format_sort": ["res", "fps", "hdr:12", "vbr", "abr"],
        "merge_output_format": "mkv",  # mkv holds VP9/AV1/Opus without re-encoding (no quality loss)
        "outtmpl": str(OUT_DIR / "%(title)s [%(id)s].%(ext)s"),
        "noplaylist": True,
    }
    if cookies_browser:
        opts["cookiesfrombrowser"] = (cookies_browser,)
    if cookies_file:
        opts["cookiefile"] = cookies_file
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info)).with_suffix(".mkv")
    print(f"Downloaded: {path}  ({info.get('width')}x{info.get('height')} @ {info.get('fps')}fps)")
    return path


def upscale_ffmpeg(src: Path, factor: int) -> Path:
    dst = src.with_name(f"{src.stem}.x{factor}.mp4")
    vf = f"scale=iw*{factor}:ih*{factor}:flags=lanczos,unsharp=5:5:0.8:3:3:0.0,hqdn3d=1.5:1.5:6:6"
    subprocess.run([
        "ffmpeg", "-y", "-i", str(src), "-vf", vf,
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k", str(dst),
    ], check=True)
    return dst


def upscale_ai(src: Path, factor: int) -> Path:
    """Frame-by-frame upscaling with Real-ESRGAN (much better than interpolation)."""
    exe = shutil.which("realesrgan-ncnn-vulkan")
    if not exe:
        sys.exit("realesrgan-ncnn-vulkan not found. Download it from "
                 "https://github.com/xinntao/Real-ESRGAN/releases and put it on PATH.")
    fps = subprocess.run(
        ["ffprobe", "-v", "0", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
         "-of", "csv=p=0", str(src)], capture_output=True, text=True, check=True).stdout.strip()
    dst = src.with_name(f"{src.stem}.ai-x{factor}.mp4")
    with tempfile.TemporaryDirectory() as tmp:
        frames_in, frames_out = Path(tmp, "in"), Path(tmp, "out")
        frames_in.mkdir(); frames_out.mkdir()
        subprocess.run(["ffmpeg", "-i", str(src), "-qscale:v", "1", str(frames_in / "%08d.png")], check=True)
        subprocess.run([exe, "-i", str(frames_in), "-o", str(frames_out),
                        "-n", "realesrgan-x4plus", "-s", str(factor)], check=True)
        subprocess.run([
            "ffmpeg", "-y", "-framerate", fps, "-i", str(frames_out / "%08d.png"),
            "-i", str(src), "-map", "0:v", "-map", "1:a?",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k", str(dst),
        ], check=True)
    return dst


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url")
    p.add_argument("--upscale", type=int, choices=[2, 3, 4], help="upscale factor after download")
    p.add_argument("--ai", action="store_true", help="use Real-ESRGAN instead of ffmpeg for upscaling")
    p.add_argument("--cookies-from-browser", help="e.g. chrome, firefox, edge")
    p.add_argument("--cookies", help="path to a cookies.txt file")
    a = p.parse_args()

    path = download(a.url, a.cookies_from_browser, a.cookies)
    if a.upscale:
        out = upscale_ai(path, a.upscale) if a.ai else upscale_ffmpeg(path, a.upscale)
        print(f"Upscaled: {out}")


if __name__ == "__main__":
    main()
