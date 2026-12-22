//! Core runtime value, frame, 2D shape, and selection types for PartDown 2.

use nodecraft_partdown::Expr;

use super::helpers::{cross3, dot3, normalize3};
use crate::scx_host::BodyHandle;

/// 3D orthonormal frame (origin + X, Y, Z axes in mm).
#[derive(Clone, Copy, Debug)]
pub(super) struct PdFrame {
    pub(super) origin: [f64; 3],
    pub(super) x: [f64; 3],
    pub(super) y: [f64; 3],
    pub(super) z: [f64; 3],
}

impl PdFrame {
    pub(super) fn xy(offset: f64) -> Self {
        Self {
            origin: [0.0, 0.0, offset],
            x: [1.0, 0.0, 0.0],
            y: [0.0, 1.0, 0.0],
            z: [0.0, 0.0, 1.0],
        }
    }

    pub(super) fn xz(offset: f64) -> Self {
        // PartDown spec: xz has x=+X, y=+Z, extrudes toward -Y.
        Self {
            origin: [0.0, -offset, 0.0],
            x: [1.0, 0.0, 0.0],
            y: [0.0, 0.0, 1.0],
            z: [0.0, -1.0, 0.0],
        }
    }

    pub(super) fn yz(offset: f64) -> Self {
        Self {
            origin: [offset, 0.0, 0.0],
            x: [0.0, 1.0, 0.0],
            y: [0.0, 0.0, 1.0],
            z: [1.0, 0.0, 0.0],
        }
    }

    pub(super) fn from_origin_z(
        origin: [f64; 3],
        z_raw: [f64; 3],
        x_hint: Option<[f64; 3]>,
    ) -> Self {
        let z = normalize3(z_raw).unwrap_or([0.0, 0.0, 1.0]);
        let ref_x = x_hint
            .and_then(normalize3)
            .filter(|xh| dot3(*xh, z).abs() < 0.999)
            .unwrap_or_else(|| {
                if z[2].abs() < 0.9 { cross3([0.0, 0.0, 1.0], z) } else { [1.0, 0.0, 0.0] }
            });
        // Gram-Schmidt orthogonalization
        let d = dot3(ref_x, z);
        let x = normalize3([ref_x[0] - d * z[0], ref_x[1] - d * z[1], ref_x[2] - d * z[2]])
            .unwrap_or([1.0, 0.0, 0.0]);
        let y = normalize3(cross3(z, x)).unwrap_or([0.0, 1.0, 0.0]);
        Self { origin, x, y, z }
    }

    pub(super) fn to_world(&self, p: [f64; 3]) -> [f64; 3] {
        [
            self.origin[0] + p[0] * self.x[0] + p[1] * self.y[0] + p[2] * self.z[0],
            self.origin[1] + p[0] * self.x[1] + p[1] * self.y[1] + p[2] * self.z[1],
            self.origin[2] + p[0] * self.x[2] + p[1] * self.y[2] + p[2] * self.z[2],
        ]
    }

    pub(super) fn to_affine(&self) -> scx_num::math::Affine {
        let a = nodecraft_exact::Affine3::from_rows([
            [self.x[0], self.y[0], self.z[0], self.origin[0]],
            [self.x[1], self.y[1], self.z[1], self.origin[1]],
            [self.x[2], self.y[2], self.z[2], self.origin[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        nodecraft_exact::affine_to_scx(a)
    }
}

#[derive(Clone, Debug)]
pub(super) struct Shape2D {
    pub(super) add_loops: Vec<Vec<[f64; 2]>>,
    pub(super) sub_loops: Vec<Vec<[f64; 2]>>,
}

impl Shape2D {
    pub(super) fn from_loop(pts: Vec<[f64; 2]>) -> Self {
        Self { add_loops: vec![pts], sub_loops: Vec::new() }
    }

    pub(super) fn union_with(&self, other: &Self) -> Self {
        let mut add = self.add_loops.clone();
        add.extend(other.add_loops.iter().cloned());
        let mut sub = self.sub_loops.clone();
        sub.extend(other.sub_loops.iter().cloned());
        Self { add_loops: add, sub_loops: sub }
    }

    pub(super) fn subtract(&self, other: &Self) -> Self {
        let mut sub = self.sub_loops.clone();
        sub.extend(other.add_loops.iter().cloned());
        Self { add_loops: self.add_loops.clone(), sub_loops: sub }
    }

    pub(super) fn transform(&self, f: impl Fn([f64; 2]) -> [f64; 2]) -> Self {
        Self {
            add_loops: self.add_loops.iter().map(|l| l.iter().map(|&p| f(p)).collect()).collect(),
            sub_loops: self.sub_loops.iter().map(|l| l.iter().map(|&p| f(p)).collect()).collect(),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct PdSketch {
    pub(super) plane: PdFrame,
    pub(super) shape: Shape2D,
}

#[derive(Clone, Debug)]
pub(super) struct FeatureRecord {
    pub(super) bounds: [f64; 6],
    /// Optional separate body handle for feature-scoped operations (`repeat`, `spin`, `mirror`).
    pub(super) tool_body: Option<BodyHandle>,
    pub(super) is_cut: bool,
}

#[derive(Clone, Debug)]
pub(super) struct FaceSelection {
    /// Approximate bounding box of the referenced feature (if any).
    pub(super) feature_bounds: Option<[f64; 6]>,
    /// Direction tag: "top", "bottom", "front", "back", "left", "right", "sides", "all"
    pub(super) dir: String,
    pub(super) near: Option<[f64; 3]>,
}

#[derive(Clone, Debug)]
pub(super) struct EdgeQuery {
    pub(super) faces_a: Option<FaceSelection>,
    pub(super) faces_b: Option<FaceSelection>,
    pub(super) filter: Option<String>,
    pub(super) near: Option<[f64; 3]>,
}

#[derive(Clone, Debug)]
pub(super) enum PdValue {
    Number(f64),
    Bool(bool),
    String(String),
    List(Vec<PdValue>),
    Frame(PdFrame),
    Sketch(PdSketch),
    Shape2D(Shape2D),
    Face(FaceSelection),
    Edges(EdgeQuery),
    Feature(String),
    Formula { params: Vec<String>, body: Expr },
    None,
}

impl PdValue {
    pub(super) fn as_f64(&self) -> Result<f64, String> {
        match self {
            Self::Number(n) => Ok(*n),
            Self::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            other => Err(format!("expected number, got {other:?}")),
        }
    }

    pub(super) fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Number(n) => *n != 0.0,
            _ => false,
        }
    }

    pub(super) fn as_point2(&self) -> Result<[f64; 2], String> {
        match self {
            Self::List(items) if items.len() >= 2 => Ok([items[0].as_f64()?, items[1].as_f64()?]),
            other => Err(format!("expected [x, y] point, got {other:?}")),
        }
    }

    pub(super) fn as_point3(&self) -> Result<[f64; 3], String> {
        match self {
            Self::List(items) if items.len() >= 3 => {
                Ok([items[0].as_f64()?, items[1].as_f64()?, items[2].as_f64()?])
            }
            Self::List(items) if items.len() == 2 => {
                Ok([items[0].as_f64()?, items[1].as_f64()?, 0.0])
            }
            other => Err(format!("expected [x, y, z] point, got {other:?}")),
        }
    }

    pub(super) fn as_points2(&self) -> Result<Vec<[f64; 2]>, String> {
        match self {
            Self::List(items) => {
                if items.is_empty() {
                    return Ok(Vec::new());
                }
                if matches!(items[0], Self::Number(_)) {
                    return Ok(vec![self.as_point2()?]);
                }
                items.iter().map(Self::as_point2).collect()
            }
            other => Err(format!("expected point or list of points, got {other:?}")),
        }
    }
}
