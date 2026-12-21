use image::{imageops::FilterType, DynamicImage, ImageBuffer, Rgb, RgbImage};
use std::path::Path;

pub const ALIGN: u32 = 32;
pub const MAX_LATENT_TOKENS: u32 = 4096;
pub const LATENT_STRIDE: u32 = 16;
pub const DEFAULT_SIZE: &str = "288";

pub fn parse_size_preset(size: &str) -> Result<(u32, u32), String> {
    match size {
        "288" => Ok((288, 1)),
        "384" => Ok((384, 1)),
        "480" => Ok((480, 1)),
        "288x2" => Ok((288, 2)),
        "384x2" => Ok((384, 2)),
        "480x2" => Ok((480, 2)),
        "512" => Ok((512, 1)),
        "640" => Ok((640, 1)),
        "768" => Ok((768, 1)),
        _ => Err(format!("Unsupported size preset: {}", size)),
    }
}

pub fn available_sizes(upscale: bool) -> Vec<&'static str> {
    let mut sizes = vec!["288", "384", "480", "512", "640", "768"];
    if upscale {
        sizes.extend(["288x2", "384x2", "480x2"]);
    }
    sizes
}

/// Each engine has one immutable model root. Polling status must not re-read
/// the weight each time; an explicit 2x apply always verifies before teardown.
#[derive(Default)]
pub struct UpscalerCheck(std::sync::Mutex<Option<(std::time::SystemTime, bool)>>);

impl UpscalerCheck {
    pub fn available(&self, root: &Path, recheck: bool) -> bool {
        use sha2::{Digest, Sha256};
        static ENTRY: std::sync::OnceLock<Option<crate::models::FileEntry>> = std::sync::OnceLock::new();
        let Some(entry) = ENTRY.get_or_init(|| {
            let manifest: crate::models::Manifest =
                serde_json::from_str(include_str!("../resources/model-manifest.json")).ok()?;
            manifest.component("upscale")?.files.iter()
                .find(|file| file.path == "upscale_models/nanovsr_644k_x4.safetensors").cloned()
        }) else { return false; };
        let path = root.join(&entry.path);
        let Ok(meta) = path.metadata() else { return false; };
        if !meta.is_file() || meta.len() != entry.size {
            return false;
        }
        let modified = meta.modified().ok();
        let mut cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if !recheck {
            if let (Some(stamp), Some((previous, available))) = (modified, *cache) {
                if stamp == previous { return available; }
            }
        }
        let verified = std::fs::read(&path).is_ok_and(|data| {
            format!("{:x}", Sha256::digest(data)).eq_ignore_ascii_case(&entry.sha256)
        });
        *cache = modified.map(|stamp| (stamp, verified));
        verified
    }
}

fn align_down(v: f64) -> u32 {
    let n = (v.round() as u32) / ALIGN * ALIGN;
    n.max(ALIGN)
}

fn align_up(v: f64) -> u32 {
    let n = ((v.round() as u32 + ALIGN - 1) / ALIGN) * ALIGN;
    n.max(ALIGN)
}

pub fn target_dimensions(src_w: u32, src_h: u32, short_side: u32, fit: &str) -> (u32, u32) {
    let portrait = src_h >= src_w;
    let (short_src, long_src) = if portrait {
        (src_w as f64, src_h as f64)
    } else {
        (src_h as f64, src_w as f64)
    };
    let scaled_long = (short_side as f64) * (long_src / short_src.max(1.0));
    let mut long_aligned = if fit == "crop" {
        align_down(scaled_long)
    } else {
        align_up(scaled_long)
    };
    let mut short_aligned = align_down(short_side as f64);

    let (mut out_w, mut out_h) = if portrait {
        (short_aligned, long_aligned)
    } else {
        (long_aligned, short_aligned)
    };

    // Clamp to 4096 latent tokens at stride 16
    while (out_w / LATENT_STRIDE) * (out_h / LATENT_STRIDE) > MAX_LATENT_TOKENS {
        if out_w >= out_h && out_w > ALIGN {
            out_w -= ALIGN;
        } else if out_h > ALIGN {
            out_h -= ALIGN;
        } else {
            break;
        }
        short_aligned = out_w.min(out_h);
        long_aligned = out_w.max(out_h);
        let _ = (short_aligned, long_aligned);
    }

    (out_w, out_h)
}

fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let mut i = idx;
    let span = len as isize;
    while i < 0 || i >= span {
        if i < 0 {
            i = -i;
        }
        if i >= span {
            i = 2 * span - 2 - i;
        }
    }
    i as usize
}

fn box_blur_separable(img: &RgbImage, radius: u32) -> RgbImage {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let rx = (radius as usize).min((w / 2).max(1));
    let ry = (radius as usize).min((h / 2).max(1));

    let mut horiz = vec![0.0f32; w * h * 3];
    let win_x = (2 * rx + 1) as f32;
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for dx in -(rx as isize)..=(rx as isize) {
                let sx = reflect_index(x as isize + dx, w);
                let p = img.get_pixel(sx as u32, y as u32);
                acc[0] += p[0] as f32;
                acc[1] += p[1] as f32;
                acc[2] += p[2] as f32;
            }
            let base = (y * w + x) * 3;
            horiz[base] = acc[0] / win_x;
            horiz[base + 1] = acc[1] / win_x;
            horiz[base + 2] = acc[2] / win_x;
        }
    }

    let mut out = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(w as u32, h as u32);
    let win_y = (2 * ry + 1) as f32;
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for dy in -(ry as isize)..=(ry as isize) {
                let sy = reflect_index(y as isize + dy, h);
                let base = (sy * w + x) * 3;
                acc[0] += horiz[base];
                acc[1] += horiz[base + 1];
                acc[2] += horiz[base + 2];
            }
            out.put_pixel(
                x as u32,
                y as u32,
                Rgb([
                    (acc[0] / win_y).round().clamp(0.0, 255.0) as u8,
                    (acc[1] / win_y).round().clamp(0.0, 255.0) as u8,
                    (acc[2] / win_y).round().clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }
    out
}

pub fn fit_portrait(
    src_bytes: &[u8],
    out_path: &Path,
    size: &str,
    fit: &str,
) -> Result<(u32, u32, u32, u32), String> {
    let (short_side, scale) = parse_size_preset(size)?;
    let dyn_img: DynamicImage =
        image::load_from_memory(src_bytes).map_err(|e| format!("Decode image failed: {}", e))?;
    let rgb = dyn_img.to_rgb8();
    let (src_w, src_h) = rgb.dimensions();
    let (out_w, out_h) = target_dimensions(src_w, src_h, short_side, fit);

    let ratio = if fit == "crop" {
        (out_w as f64 / src_w as f64).max(out_h as f64 / src_h as f64)
    } else {
        (out_w as f64 / src_w as f64).min(out_h as f64 / src_h as f64)
    };

    let scaled_w = (src_w as f64 * ratio).round().max(1.0) as u32;
    let scaled_h = (src_h as f64 * ratio).round().max(1.0) as u32;
    let scaled = image::imageops::resize(&rgb, scaled_w, scaled_h, FilterType::CatmullRom);

    let canvas: RgbImage = if fit == "crop" {
        let left = (scaled_w.saturating_sub(out_w)) / 2;
        let top = (scaled_h.saturating_sub(out_h)) / 2;
        image::imageops::crop_imm(&scaled, left, top, out_w, out_h).to_image()
    } else {
        let mut padded = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(out_w, out_h);
        let off_x = ((out_w as isize - scaled_w as isize) / 2) as isize;
        let off_y = ((out_h as isize - scaled_h as isize) / 2) as isize;
        for y in 0..out_h {
            for x in 0..out_w {
                let sx = reflect_index(x as isize - off_x, scaled_w as usize) as u32;
                let sy = reflect_index(y as isize - off_y, scaled_h as usize) as u32;
                padded.put_pixel(x, y, *scaled.get_pixel(sx, sy));
            }
        }
        let radius = (out_w.min(out_h) / 24).max(2);
        let mut blurred = box_blur_separable(&padded, radius);
        let paste_x = out_w.saturating_sub(scaled_w) / 2;
        let paste_y = out_h.saturating_sub(scaled_h) / 2;
        for y in 0..scaled_h.min(out_h) {
            for x in 0..scaled_w.min(out_w) {
                blurred.put_pixel(paste_x + x, paste_y + y, *scaled.get_pixel(x, y));
            }
        }
        blurred
    };

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    canvas
        .save_with_format(out_path, image::ImageFormat::Png)
        .map_err(|e| format!("Save portrait PNG failed: {}", e))?;

    Ok((out_w, out_h, out_w * scale, out_h * scale))
}
