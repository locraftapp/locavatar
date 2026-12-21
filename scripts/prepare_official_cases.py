#!/usr/bin/env python3
"""Download and prepare all 18 official test cases from docs/OFFICIAL_TEST_CASES.md.

Uses ffmpeg direct HTTP range clipping (-t 6.0) for large showcase MP4s so we download
only ~2 MB per video instead of 50-100 MB, running in parallel across 6 threads.
"""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "runs" / "official_inputs"

H3_CASES = [
    {
        "id": "30_refa2v",
        "title": "D069 英文竖屏 (RefA2V)",
        "group": "h3_refa2v",
        "mode": "refa2v",
        "ref_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/30_refa2v/reference.jpg",
        "audio_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/30_refa2v/audio.wav",
        "official_url": "https://www.sensenova.ai/realita/media/d069-refa2v.mp4",
    },
    {
        "id": "28_refa2v",
        "title": "D058 英文竖屏 (RefA2V)",
        "group": "h3_refa2v",
        "mode": "refa2v",
        "ref_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/28_refa2v/reference.jpg",
        "audio_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/28_refa2v/audio.wav",
        "official_url": "https://www.sensenova.ai/realita/media/d058-refa2v.mp4",
    },
    {
        "id": "09_refa2va",
        "title": "中文女生切块控制 (RefA2VA)",
        "group": "h3_refa2va",
        "mode": "refa2va",
        "ref_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/09_refa2va/reference.png",
        "audio_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/09_refa2va/audio.wav",
        "official_url": "https://github.com/user-attachments/assets/f6a005bf-3a7f-4735-90f0-41705f688acd",
    },
    {
        "id": "07_refa2va",
        "title": "中文健身举哑铃 (RefA2VA)",
        "group": "h3_refa2va",
        "mode": "refa2va",
        "ref_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/07_refa2va/reference.png",
        "audio_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/07_refa2va/audio.wav",
        "official_url": "https://www.sensenova.ai/realita/media/r015-r005-dumbbell-color-refa2va.mp4",
    },
    {
        "id": "25_refa2va",
        "title": "滑雪粉发女孩 (RefA2VA)",
        "group": "h3_refa2va",
        "mode": "refa2va",
        "ref_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/25_refa2va/reference.jpg",
        "audio_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/25_refa2va/audio.wav",
        "official_url": "https://github.com/user-attachments/assets/fe7ca8b0-630c-4b35-a5e8-439e61dbed33",
    },
    {
        "id": "10_refa2va",
        "title": "2D 动漫中文角色 (RefA2VA)",
        "group": "h3_refa2va",
        "mode": "refa2va",
        "ref_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/10_refa2va/reference.jpg",
        "audio_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/10_refa2va/audio.wav",
        "official_url": "https://github.com/user-attachments/assets/d0362eda-2d42-4474-a529-3ea1b1ab6366",
    },
    {
        "id": "01_refa2va",
        "title": "波兰语横屏口播 (RefA2VA)",
        "group": "h3_refa2va",
        "mode": "refa2va",
        "ref_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/01_refa2va/reference.jpg",
        "audio_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/01_refa2va/audio.wav",
        "official_url": "https://github.com/user-attachments/assets/57eeffad-1192-47eb-9905-982a87a3e137",
    },
    {
        "id": "05_refa2va",
        "title": "哥伦布中文横屏 (RefA2VA)",
        "group": "h3_refa2va",
        "mode": "refa2va",
        "ref_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/05_refa2va/reference.png",
        "audio_url": "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/05_refa2va/audio.wav",
        "official_url": "https://www.sensenova.ai/realita/media/r015-r005-columbus-refa2va.mp4",
    },
]

S3_SHOWCASE_CASES = [
    ("vidu_s3_en_wiki", "Vidu-S3 EN Wiki 主播", "s3_en", "https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-wiki-4c12c0d9.mp4",
     "A friendly English-speaking host talking naturally to the camera with expressive facial expressions and hand gestures."),
    ("vidu_s3_en_01", "Vidu-S3 EN Companionship 01", "s3_en", "https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-dec05-01-7413039d.mp4",
     "A person speaking warmly to the camera in English with natural lip-sync, eye contact, and subtle head movement."),
    ("vidu_s3_en_02", "Vidu-S3 EN Companionship 02", "s3_en", "https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-dec05-02-910e0fd5.mp4",
     "A person talking expressively to the camera in English with natural facial movements and smooth gestures."),
    ("vidu_s3_en_03", "Vidu-S3 EN Companionship 03", "s3_en", "https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-dec05-03-91548c5f.mp4",
     "A person speaking naturally to the camera in English with lively expressions and steady framing."),
    ("vidu_s3_avatar_cap", "Vidu-S3 Avatar Capability", "s3_en", "https://image01.cf.vidu.studio/vidu/media-asset/vidu-s3-avatar-capability-v2-desktop-b9bcee7c.mp4",
     "A digital avatar speaking clearly to the camera with accurate lip-sync and expressive natural gestures."),
    ("vidu_s3_zh_03", "Vidu-S3 ZH Companionship 03", "s3_zh", "https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-companionship-zh-03-f13e6be7.mp4",
     "一位中文主播面向镜头自然流畅地讲话，表情生动，口型清晰，伴有轻微自然的头部和手势动作。"),
    ("vidu_s3_zh_04", "Vidu-S3 ZH Companionship 04", "s3_zh", "https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-companionship-zh-04-c0fbeac7.mp4",
     "一位中文主播面向镜头亲切交谈，眼神自然，表情丰富，口型与语音精准同步。"),
    ("vidu_s3_zh_interactive", "Vidu-S3 ZH Interactive 01", "s3_zh", "https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-interactive-01-66443f1a.mp4",
     "一位中文角色面向镜头生动地互动对话，神态自然，口型同步，动作流畅。"),
    ("vidu_s3_zh_group", "Vidu-S3 ZH Group", "s3_zh", "https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-companionship-zh-group-5097e142.mp4",
     "一位中文主播面向镜头自然表达与讲解，表情细腻，口型准确，画面稳定清晰。"),
]


def download_file(url: str, dst: Path, max_time: int = 60) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1024:
        return True
    tmp = dst.with_suffix(dst.suffix + ".part")
    cmd = [
        "curl.exe", "-sSL", "--retry", "2", "--retry-delay", "1",
        "--connect-timeout", "15", "--max-time", str(max_time),
        "-A", "Mozilla/5.0 LocAvatar/1.0",
        "-o", str(tmp), url,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.is_file() or tmp.stat().st_size < 100:
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dst)
    return True


def run_ffmpeg(args: list[str], timeout: int = 45) -> bool:
    try:
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except Exception:
        return False


def clip_remote_mp4(url: str, out_mp4: Path, dur: str = "6.0") -> bool:
    if out_mp4.is_file() and out_mp4.stat().st_size > 10000:
        return True
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_mp4.with_suffix(".clip.mp4")
    ok = run_ffmpeg([
        "-user_agent", "Mozilla/5.0 LocAvatar/1.0",
        "-i", url, "-t", dur,
        "-c:v", "libx264", "-crf", "20", "-preset", "fast",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
        str(tmp),
    ], timeout=60)
    if ok and tmp.is_file() and tmp.stat().st_size > 10000:
        tmp.replace(out_mp4)
        return True
    tmp.unlink(missing_ok=True)
    return False


def prep_h3_case(item: dict, examples_by_id: dict) -> dict | None:
    cid = item["id"]
    cdir = OUT_ROOT / "h3" / cid
    cdir.mkdir(parents=True, exist_ok=True)
    ext = Path(item["ref_url"]).suffix or ".png"
    ref_path = cdir / f"reference{ext}"
    aud_path = cdir / "audio.wav"
    off_5s = cdir / "official_6s.mp4"

    ok_ref = download_file(item["ref_url"], ref_path, max_time=45)
    ok_aud = download_file(item["audio_url"], aud_path, max_time=60)
    ok_off = clip_remote_mp4(item["official_url"], off_5s, dur="6.0")
    if not ok_ref or not ok_aud:
        print(f"  [ERROR] H3 {cid}: ref={ok_ref} aud={ok_aud}", flush=True)
        return None

    with Image.open(ref_path) as im:
        ow, oh = im.size

    s3_wav = cdir / "s3_driving_6s.wav"
    if not s3_wav.is_file():
        if item["mode"] == "refa2v":
            run_ffmpeg(["-i", str(aud_path), "-t", "6.0", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(s3_wav)])
        elif ok_off:
            run_ffmpeg(["-i", str(off_5s), "-vn", "-t", "6.0", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(s3_wav)])
        if not s3_wav.is_file():
            run_ffmpeg(["-stream_loop", "3", "-i", str(aud_path), "-t", "6.0", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(s3_wav)])

    ex = examples_by_id.get(cid, {})
    global_prompt = ex.get("global_text") or ex.get("global_prompt") or ex.get("prompt") or (
        "A person speaking naturally to the camera with expressive facial expressions and accurate lip-sync."
    )
    motion_prompt = ""
    segs = ex.get("segments") or ex.get("motion_prompts") or []
    if isinstance(segs, list) and segs:
        first = segs[0]
        motion_prompt = first.get("prompt", "") if isinstance(first, dict) else str(first)

    print(f"  [OK H3] {cid} ({ow}x{oh}, off={ok_off})", flush=True)
    return {
        "id": cid,
        "title": item["title"],
        "group": item["group"],
        "h3_mode": item["mode"],
        "orig_width": ow,
        "orig_height": oh,
        "reference_image": str(ref_path.resolve()),
        "h3_audio": str(aud_path.resolve()),
        "s3_audio": str(s3_wav.resolve()),
        "official_mp4": str(off_5s.resolve()) if ok_off else "",
        "prompt": global_prompt,
        "motion_prompt": motion_prompt,
        "s3_prompt_file": "",
    }


def prep_s3_showcase(row: tuple) -> dict | None:
    cid, title, grp, mp4_url, default_prompt = row
    cdir = OUT_ROOT / "s3" / cid
    cdir.mkdir(parents=True, exist_ok=True)
    off_6s = cdir / "official_6s.mp4"
    ref_png = cdir / "reference.png"
    h3_wav = cdir / "h3_driving_6s.wav"
    s3_wav = cdir / "s3_driving_6s.wav"

    ok_clip = clip_remote_mp4(mp4_url, off_6s, dur="6.0")
    if not ok_clip:
        # Fallback: direct curl download
        raw_mp4 = cdir / "official.mp4"
        if not download_file(mp4_url, raw_mp4, max_time=90):
            print(f"  [ERROR] S3 {cid}: download failed", flush=True)
            return None
        run_ffmpeg(["-i", str(raw_mp4), "-t", "6.0", "-c:v", "libx264", "-crf", "20", "-preset", "fast", "-c:a", "aac", "-b:a", "128k", str(off_6s)])
        raw_mp4.unlink(missing_ok=True)

    if not ref_png.is_file():
        run_ffmpeg(["-i", str(off_6s), "-vframes", "1", str(ref_png)])
    if not h3_wav.is_file():
        run_ffmpeg(["-i", str(off_6s), "-vn", "-t", "6.0", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", str(h3_wav)])
    if not s3_wav.is_file():
        run_ffmpeg(["-i", str(off_6s), "-vn", "-t", "6.0", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(s3_wav)])

    with Image.open(ref_png) as im:
        ow, oh = im.size

    print(f"  [OK S3] {cid} ({ow}x{oh})", flush=True)
    return {
        "id": cid,
        "title": title,
        "group": grp,
        "h3_mode": "refa2v",
        "orig_width": ow,
        "orig_height": oh,
        "reference_image": str(ref_png.resolve()),
        "h3_audio": str(h3_wav.resolve()),
        "s3_audio": str(s3_wav.resolve()),
        "official_mp4": str(off_6s.resolve()),
        "prompt": default_prompt,
        "motion_prompt": default_prompt,
        "s3_prompt_file": "",
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    examples_json = OUT_ROOT / "examples.json"
    download_file(
        "https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/examples.json",
        examples_json,
    )
    examples_by_id: dict[str, dict] = {}
    if examples_json.is_file():
        raw_ex = json.loads(examples_json.read_text(encoding="utf-8"))
        if isinstance(raw_ex, list):
            for item in raw_ex:
                cid = item.get("id") or item.get("name") or ""
                if not cid:
                    ref_s = str(item.get("reference_image") or item.get("image") or item.get("ref_image") or "")
                    for part in ref_s.replace("\\", "/").split("/"):
                        if "_ref" in part:
                            cid = part
                            break
                if cid:
                    examples_by_id[cid] = item
        elif isinstance(raw_ex, dict):
            examples_by_id = raw_ex

    results_by_id: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(prep_h3_case, item, examples_by_id) for item in H3_CASES]
        futs += [ex.submit(prep_s3_showcase, row) for row in S3_SHOWCASE_CASES]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            if r:
                results_by_id[r["id"]] = r

    # Local avatar_example
    ex_img = REPO_ROOT / "assets" / "demo" / "avatar_example_image.png"
    ex_aud = REPO_ROOT / "assets" / "demo" / "avatar_example_audio.wav"
    ex_prm = REPO_ROOT / "assets" / "demo" / "avatar_example_prompt.json"
    if ex_img.is_file() and ex_aud.is_file():
        cdir = OUT_ROOT / "s3" / "avatar_example"
        cdir.mkdir(parents=True, exist_ok=True)
        with Image.open(ex_img) as im:
            ow, oh = im.size
        h3_wav = cdir / "h3_driving_6s.wav"
        if not h3_wav.is_file():
            run_ffmpeg(["-i", str(ex_aud), "-t", "6.0", "-ar", "32000", "-ac", "2", "-c:a", "pcm_s16le", str(h3_wav)])
        prm_data = json.loads(ex_prm.read_text(encoding="utf-8"))
        first_prompt = prm_data[0]["prompt"] if isinstance(prm_data, list) and prm_data else "A smiling female host speaking naturally to the camera."
        results_by_id["avatar_example"] = {
            "id": "avatar_example",
            "title": "Vidu-S3 官方离线测试集 (avatar_example)",
            "group": "s3_official",
            "h3_mode": "refa2v",
            "orig_width": ow,
            "orig_height": oh,
            "reference_image": str(ex_img.resolve()),
            "h3_audio": str(h3_wav.resolve()),
            "s3_audio": str(ex_aud.resolve()),
            "official_mp4": str((REPO_ROOT / "docs" / "videos" / "demo-en.mp4").resolve()) if (REPO_ROOT / "docs" / "videos" / "demo-en.mp4").is_file() else "",
            "prompt": first_prompt,
            "motion_prompt": first_prompt,
            "s3_prompt_file": str(ex_prm.resolve()),
        }
        print(f"  [OK S3] avatar_example ({ow}x{oh})", flush=True)

    order = [c["id"] for c in H3_CASES] + ["avatar_example"] + [r[0] for r in S3_SHOWCASE_CASES]
    manifest = [results_by_id[k] for k in order if k in results_by_id]
    out_manifest = OUT_ROOT / "cases_manifest.json"
    out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(manifest)}/18 cases -> {out_manifest}", flush=True)


if __name__ == "__main__":
    main()
