//! Pure-Rust + WGSL GPU Optical Ray-Tracing & Lumia Caustics Engine.
//!
//! Operates directly on tessellated B-Rep mesh sidecars (with smooth
//! interpolated B-Rep vertex normals) so upstream exact CAD B-Reps pass
//! through untouched downstream. Supports:
//! - Exact Snell refraction, Total Internal Reflection (TIR), unpolarized
//!   Fresnel reflectance, Cauchy dispersion from `(n_d, V_d)`, Beer-Lambert
//!   volumetric absorption, and microfacet roughness scatter (frosted / lumia).
//! - Parallel Rayon CPU solver (3D spectral ray bundles, focal length, RMS spot
//!   radius, headless CLI & tests).
//! - `wgpu` WGSL compute shader solver (`feature = "gpu"`) for high-ray-count
//!   real-time lumia / caustic irradiance maps on `optical_screen` targets.

pub mod bvh;
pub mod cpu;
#[cfg(feature = "gpu")]
pub mod gpu;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

pub use bvh::{OpticsBvh, OpticsBvhNode, OpticsTriangle, OpticsVertex, RayHit};
pub use cpu::trace_scene_cpu;
#[cfg(feature = "gpu")]
pub use gpu::trace_screens_gpu;

/// Surface interaction class for optical tracing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum OpticalSurfaceKind {
    Dielectric = 0,
    Mirror = 1,
    Diffuse = 2,
    Absorber = 3,
}

/// Physical optical material properties (GPU/CPU shared layout).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct OpticalMaterial {
    /// Refractive index at Fraunhofer d-line (587.56 nm).
    pub ior_d: f32,
    /// Abbe number V_d (higher = lower dispersion; 0 = non-dispersive).
    pub abbe: f32,
    /// Beer-Lambert absorption coefficient (1 / mm).
    pub absorption: f32,
    /// Microfacet surface roughness in `[0, 1]` (0 = specular, >0 = frosted/lumia).
    pub roughness: f32,
    /// Mirror / surface reflectivity in `[0, 1]`.
    pub reflectivity: f32,
    /// Encoded [`OpticalSurfaceKind`] (`0=Dielectric, 1=Mirror, 2=Diffuse, 3=Absorber`).
    pub kind: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

impl Default for OpticalMaterial {
    fn default() -> Self {
        Self::from_preset("bk7")
    }
}

impl OpticalMaterial {
    /// Standard optical glass / surface presets with real-world `(n_d, V_d)`.
    #[must_use]
    pub fn from_preset(preset: &str) -> Self {
        match preset.to_ascii_lowercase().as_str() {
            "bk7" | "glass" => Self {
                ior_d: 1.5168,
                abbe: 64.17,
                absorption: 0.0005,
                roughness: 0.0,
                reflectivity: 0.04,
                kind: OpticalSurfaceKind::Dielectric as u32,
                _pad0: 0,
                _pad1: 0,
            },
            "fused_silica" | "silica" | "quartz" => Self {
                ior_d: 1.4585,
                abbe: 67.82,
                absorption: 0.0002,
                roughness: 0.0,
                reflectivity: 0.035,
                kind: OpticalSurfaceKind::Dielectric as u32,
                _pad0: 0,
                _pad1: 0,
            },
            "pmma" | "acrylic" => Self {
                ior_d: 1.4917,
                abbe: 57.4,
                absorption: 0.001,
                roughness: 0.0,
                reflectivity: 0.04,
                kind: OpticalSurfaceKind::Dielectric as u32,
                _pad0: 0,
                _pad1: 0,
            },
            "polycarbonate" | "pc" => Self {
                ior_d: 1.5855,
                abbe: 29.9,
                absorption: 0.0015,
                roughness: 0.0,
                reflectivity: 0.05,
                kind: OpticalSurfaceKind::Dielectric as u32,
                _pad0: 0,
                _pad1: 0,
            },
            "sf11" | "flint" => Self {
                ior_d: 1.7847,
                abbe: 25.76,
                absorption: 0.001,
                roughness: 0.0,
                reflectivity: 0.08,
                kind: OpticalSurfaceKind::Dielectric as u32,
                _pad0: 0,
                _pad1: 0,
            },
            "sapphire" => Self {
                ior_d: 1.7682,
                abbe: 72.2,
                absorption: 0.0003,
                roughness: 0.0,
                reflectivity: 0.077,
                kind: OpticalSurfaceKind::Dielectric as u32,
                _pad0: 0,
                _pad1: 0,
            },
            "frosted" | "lumia" => Self {
                ior_d: 1.52,
                abbe: 42.0,
                absorption: 0.001,
                roughness: 0.06,
                reflectivity: 0.04,
                kind: OpticalSurfaceKind::Dielectric as u32,
                _pad0: 0,
                _pad1: 0,
            },
            "mirror" | "mirror_al" | "mirror_ag" => Self {
                ior_d: 1.0,
                abbe: 0.0,
                absorption: 0.0,
                roughness: 0.0,
                reflectivity: 0.96,
                kind: OpticalSurfaceKind::Mirror as u32,
                _pad0: 0,
                _pad1: 0,
            },
            "diffuse" => Self {
                ior_d: 1.0,
                abbe: 0.0,
                absorption: 0.0,
                roughness: 0.85,
                reflectivity: 0.75,
                kind: OpticalSurfaceKind::Diffuse as u32,
                _pad0: 0,
                _pad1: 0,
            },
            "absorber" | "baffle" => Self {
                ior_d: 1.0,
                abbe: 0.0,
                absorption: 1.0,
                roughness: 1.0,
                reflectivity: 0.0,
                kind: OpticalSurfaceKind::Absorber as u32,
                _pad0: 0,
                _pad1: 0,
            },
            _ => Self {
                ior_d: 1.5168,
                abbe: 64.17,
                absorption: 0.0005,
                roughness: 0.0,
                reflectivity: 0.04,
                kind: OpticalSurfaceKind::Dielectric as u32,
                _pad0: 0,
                _pad1: 0,
            },
        }
    }

    /// Cauchy dispersion `n(lambda)` derived from `(n_d, V_d)` using the
    /// Fraunhofer F (486.13 nm), d (587.56 nm), and C (656.27 nm) lines.
    #[must_use]
    pub fn ior_at_wavelength_nm(&self, lambda_nm: f32) -> f32 {
        let nd = self.ior_d.max(1.0);
        if self.abbe <= 1.0 {
            return nd;
        }
        // 1 / lambda_F^2 - 1 / lambda_C^2 in um^-2
        let inv_f2: f32 = 1.0 / (0.48613 * 0.48613);
        let inv_c2: f32 = 1.0 / (0.65627 * 0.65627);
        let inv_d2: f32 = 1.0 / (0.58756 * 0.58756);
        let b = (nd - 1.0) / (self.abbe * (inv_f2 - inv_c2));
        let a = nd - b * inv_d2;
        let lam_um = (lambda_nm * 0.001).clamp(0.35, 1.5);
        (a + b / (lam_um * lam_um)).max(1.0)
    }
}

/// Smooth CIE-like spectral wavelength (380..700 nm) to linear RGB.
#[must_use]
pub fn wavelength_nm_to_rgb(lambda_nm: f32) -> [f32; 3] {
    let l = lambda_nm;
    let (r, g, b) = if (380.0..440.0).contains(&l) {
        (-(l - 440.0) / (440.0 - 380.0), 0.0, 1.0)
    } else if (440.0..490.0).contains(&l) {
        (0.0, (l - 440.0) / (490.0 - 440.0), 1.0)
    } else if (490.0..510.0).contains(&l) {
        (0.0, 1.0, -(l - 510.0) / (510.0 - 490.0))
    } else if (510.0..580.0).contains(&l) {
        ((l - 510.0) / (580.0 - 510.0), 1.0, 0.0)
    } else if (580.0..645.0).contains(&l) {
        (1.0, -(l - 645.0) / (645.0 - 580.0), 0.0)
    } else if (645.0..=750.0).contains(&l) {
        (1.0, 0.0, 0.0)
    } else {
        (1.0, 1.0, 1.0)
    };
    let factor = if (380.0..420.0).contains(&l) {
        0.3 + 0.7 * (l - 380.0) / (420.0 - 380.0)
    } else if (420.0..=680.0).contains(&l) {
        1.0
    } else if (680.0..=750.0).contains(&l) {
        0.3 + 0.7 * (750.0 - l) / (750.0 - 680.0)
    } else {
        0.5
    };
    [r * factor, g * factor, b * factor]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightKind {
    Collimated,
    Point,
    Cone,
    Slit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WavelengthMode {
    Mono,
    Rgb,
    Spectrum,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LightSource {
    pub id: String,
    pub kind: LightKind,
    pub origin_mm: [f32; 3],
    pub dir: [f32; 3],
    pub up: [f32; 3],
    pub beam_diameter_mm: f32,
    pub divergence_deg: f32,
    pub wavelength_mode: WavelengthMode,
    pub wavelength_nm: f32,
    pub ray_count: u32,
    pub intensity: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OpticalScreen {
    pub id: String,
    pub origin_mm: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub normal: [f32; 3],
    pub width_mm: f32,
    pub height_mm: f32,
    pub resolution: u32,
}

/// Complete optical scene ready for CPU or WGSL GPU solving.
#[derive(Clone, Debug)]
pub struct OpticsScene {
    pub bvh: OpticsBvh,
    pub materials: Vec<OpticalMaterial>,
    pub lights: Vec<LightSource>,
    pub screens: Vec<OpticalScreen>,
    pub max_bounces: u32,
    pub preview_rays: u32,
    pub gpu_rays: u32,
    pub exposure: f32,
}

/// One 3D ray segment for interactive viewport rendering.
#[derive(Clone, Copy, Debug)]
pub struct RaySegment {
    pub start_mm: [f32; 3],
    pub end_mm: [f32; 3],
    pub wavelength_nm: f32,
    pub color_rgb: [f32; 3],
    pub intensity: f32,
}

/// Tonemapped 2D irradiance / lumia capture on an [`OpticalScreen`].
#[derive(Clone, Debug)]
pub struct ScreenCapture {
    pub screen_id: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub hit_count: u64,
    pub centroid_mm: [f32; 2],
    pub rms_spot_mm: f32,
    pub peak_irradiance: f32,
}

/// Complete output of one optical simulation pass.
#[derive(Clone, Debug)]
pub struct OpticsResult {
    pub rays: Vec<RaySegment>,
    pub screens: Vec<ScreenCapture>,
    pub total_rays_traced: u64,
    pub total_screen_hits: u64,
    pub transmission_pct: f32,
    pub rms_spot_um: f32,
    pub estimated_focal_length_mm: Option<f32>,
    pub backend: &'static str,
    pub solve_ms: f64,
}

/// Tonemap linear HDR RGB accumulation buffer into sRGB RGBA8 using ACES filmic.
pub(crate) fn tonemap_screen_buffer(
    hdr_rgb: &[[f32; 3]],
    width: u32,
    height: u32,
    exposure: f32,
) -> (Vec<u8>, f32) {
    let mut peak = 0.0f32;
    for &[r, g, b] in hdr_rgb {
        peak = peak.max(r).max(g).max(b);
    }
    let scale = if peak > 1e-9 { (exposure.max(0.05) * 2.4) / peak } else { 0.0 };
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    for (i, &[r, g, b]) in hdr_rgb.iter().enumerate() {
        let lr = aces_filmic((r * scale).max(0.0));
        let lg = aces_filmic((g * scale).max(0.0));
        let lb = aces_filmic((b * scale).max(0.0));
        let o = i * 4;
        rgba[o] = (linear_to_srgb(lr) * 255.0).round().clamp(0.0, 255.0) as u8;
        rgba[o + 1] = (linear_to_srgb(lg) * 255.0).round().clamp(0.0, 255.0) as u8;
        rgba[o + 2] = (linear_to_srgb(lb) * 255.0).round().clamp(0.0, 255.0) as u8;
        rgba[o + 3] = 255;
    }
    (rgba, peak)
}

#[inline]
fn aces_filmic(x: f32) -> f32 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

#[inline]
fn linear_to_srgb(x: f32) -> f32 {
    if x <= 0.0031308 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cauchy_dispersion_increases_ior_toward_blue() {
        let bk7 = OpticalMaterial::from_preset("bk7");
        let n_red = bk7.ior_at_wavelength_nm(656.3);
        let n_d = bk7.ior_at_wavelength_nm(587.6);
        let n_blue = bk7.ior_at_wavelength_nm(486.1);
        assert!((n_d - 1.5168).abs() < 1e-3, "n_d={n_d}");
        assert!(n_blue > n_d && n_d > n_red, "expected n_blue > n_d > n_red");

        let sf11 = OpticalMaterial::from_preset("sf11");
        assert!(
            sf11.ior_at_wavelength_nm(486.1) - sf11.ior_at_wavelength_nm(656.3) > n_blue - n_red,
            "SF11 flint glass must disperse more strongly than BK7"
        );
    }

    #[test]
    fn cpu_tracer_refract_and_hits_optical_screen() {
        // Simple 2-triangle BK7 slab at z = 0..10 (front at z=0, back at z=10)
        // plus a collimated RGB light at z = -20 shooting +Z into a screen at z = 40.
        let verts = vec![
            OpticsVertex::new([-20.0, -20.0, 0.0], [0.0, 0.0, -1.0]),
            OpticsVertex::new([20.0, -20.0, 0.0], [0.0, 0.0, -1.0]),
            OpticsVertex::new([20.0, 20.0, 0.0], [0.0, 0.0, -1.0]),
            OpticsVertex::new([-20.0, 20.0, 0.0], [0.0, 0.0, -1.0]),
            OpticsVertex::new([-20.0, -20.0, 10.0], [0.0, 0.0, 1.0]),
            OpticsVertex::new([20.0, -20.0, 10.0], [0.0, 0.0, 1.0]),
            OpticsVertex::new([20.0, 20.0, 10.0], [0.0, 0.0, 1.0]),
            OpticsVertex::new([-20.0, 20.0, 10.0], [0.0, 0.0, 1.0]),
        ];
        let tris = vec![
            OpticsTriangle { v0: 0, v1: 2, v2: 1, mat_index: 0 },
            OpticsTriangle { v0: 0, v1: 3, v2: 2, mat_index: 0 },
            OpticsTriangle { v0: 4, v1: 5, v2: 6, mat_index: 0 },
            OpticsTriangle { v0: 4, v1: 6, v2: 7, mat_index: 0 },
        ];
        let scene = OpticsScene {
            bvh: OpticsBvh::build(verts, tris),
            materials: vec![OpticalMaterial::from_preset("bk7")],
            lights: vec![LightSource {
                id: "l1".into(),
                kind: LightKind::Collimated,
                origin_mm: [0.0, 0.0, -20.0],
                dir: [0.0, 0.0, 1.0],
                up: [0.0, 1.0, 0.0],
                beam_diameter_mm: 12.0,
                divergence_deg: 0.0,
                wavelength_mode: WavelengthMode::Rgb,
                wavelength_nm: 550.0,
                ray_count: 300,
                intensity: 1.0,
            }],
            screens: vec![OpticalScreen {
                id: "s1".into(),
                origin_mm: [0.0, 0.0, 40.0],
                right: [1.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, -1.0],
                width_mm: 40.0,
                height_mm: 40.0,
                resolution: 64,
            }],
            max_bounces: 8,
            preview_rays: 64,
            gpu_rays: 1024,
            exposure: 1.0,
        };
        let res = trace_scene_cpu(&scene);
        assert_eq!(res.total_rays_traced, 300);
        assert!(res.total_screen_hits > 200, "most rays should transmit through BK7 slab");
        assert!(res.transmission_pct > 70.0, "transmission={}", res.transmission_pct);
        assert!(!res.rays.is_empty());
        assert_eq!(res.screens.len(), 1);
        assert_eq!(res.screens[0].rgba.len(), 64 * 64 * 4);
    }
}
