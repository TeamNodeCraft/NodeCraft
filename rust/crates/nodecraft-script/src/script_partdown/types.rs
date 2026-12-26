//! Core runtime value, frame, 2D shape, and selection types for PartDown 2.

use nodecraft_partdown::Expr;
use scx_num::frame::Sense;
use scx_num::vector2d::{Point2, UnitVec2};
use scx_planar::Segment;

use super::helpers::{cross3, dot3, make_circle_2d, make_rect_2d, normalize3};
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

/// Exact analytic 2D profile loop so circles and rounded rectangles extrude
/// into true smooth cylindrical/arc B-Rep faces instead of faceted polygons.
#[derive(Clone, Debug)]
pub(super) enum Loop2D {
    Circle { center: [f64; 2], radius: f64 },
    RoundedRect { center: [f64; 2], width: f64, height: f64, corner: f64, turn_deg: f64 },
    Polygon(Vec<[f64; 2]>),
}

impl Loop2D {
    pub(super) fn to_segments(&self) -> Result<Vec<Segment>, String> {
        match *self {
            Self::Circle { center, radius } => {
                if !(center[0].is_finite()
                    && center[1].is_finite()
                    && radius.is_finite()
                    && radius > 1.0e-6)
                {
                    return Err("circle radius must be finite and positive".into());
                }
                Ok(vec![Segment::Circle {
                    centre: Point2::new(center[0], center[1]),
                    radius,
                    seam: UnitVec2::X,
                    sense: Sense::Forward,
                }])
            }
            Self::RoundedRect { center, width, height, corner, turn_deg } => {
                if !(width.is_finite() && height.is_finite() && width > 1.0e-6 && height > 1.0e-6) {
                    return Err("rect dimensions must be finite and positive".into());
                }
                let hx = width * 0.5;
                let hy = height * 0.5;
                let r = corner.max(0.0).min(hx - 1.0e-4).min(hy - 1.0e-4);
                let (sn, cs) = turn_deg.to_radians().sin_cos();
                let pt = |x: f64, y: f64| -> Point2 {
                    Point2::new(center[0] + x * cs - y * sn, center[1] + x * sn + y * cs)
                };
                if r <= 1.0e-6 {
                    let p0 = pt(-hx, -hy);
                    let p1 = pt(hx, -hy);
                    let p2 = pt(hx, hy);
                    let p3 = pt(-hx, hy);
                    return Ok(vec![
                        Segment::line(p0, p1),
                        Segment::line(p1, p2),
                        Segment::line(p2, p3),
                        Segment::line(p3, p0),
                    ]);
                }
                let b0 = pt(-hx + r, -hy);
                let b1 = pt(hx - r, -hy);
                let r0 = pt(hx, -hy + r);
                let r1 = pt(hx, hy - r);
                let t0 = pt(hx - r, hy);
                let t1 = pt(-hx + r, hy);
                let l0 = pt(-hx, hy - r);
                let l1 = pt(-hx, -hy + r);
                Ok(vec![
                    Segment::line(b0, b1),
                    Segment::Arc {
                        centre: pt(hx - r, -hy + r),
                        start: b1,
                        end: r0,
                        sense: Sense::Forward,
                    },
                    Segment::line(r0, r1),
                    Segment::Arc {
                        centre: pt(hx - r, hy - r),
                        start: r1,
                        end: t0,
                        sense: Sense::Forward,
                    },
                    Segment::line(t0, t1),
                    Segment::Arc {
                        centre: pt(-hx + r, hy - r),
                        start: t1,
                        end: l0,
                        sense: Sense::Forward,
                    },
                    Segment::line(l0, l1),
                    Segment::Arc {
                        centre: pt(-hx + r, -hy + r),
                        start: l1,
                        end: b0,
                        sense: Sense::Forward,
                    },
                ])
            }
            Self::Polygon(ref pts) => {
                if pts.len() < 3 {
                    return Err("polygon requires at least 3 points".into());
                }
                let mut signed_area_2 = 0.0;
                for i in 0..pts.len() {
                    let a = pts[i];
                    let b = pts[(i + 1) % pts.len()];
                    signed_area_2 += a[0] * b[1] - b[0] * a[1];
                }
                if signed_area_2.abs() <= 1.0e-12 {
                    return Err("polygon profile is degenerate (zero area)".into());
                }
                let mut ordered = pts.clone();
                if signed_area_2 < 0.0 {
                    ordered.reverse();
                }
                Ok((0..ordered.len())
                    .map(|i| {
                        let a = ordered[i];
                        let b = ordered[(i + 1) % ordered.len()];
                        Segment::line(Point2::new(a[0], a[1]), Point2::new(b[0], b[1]))
                    })
                    .collect())
            }
        }
    }

    pub(super) fn to_polygon(&self) -> Vec<[f64; 2]> {
        match *self {
            Self::Circle { center, radius } => make_circle_2d(center, radius, 48),
            Self::RoundedRect { center, width, height, corner, turn_deg } => {
                let mut pts = make_rect_2d(width, height, corner);
                let (sn, cs) = turn_deg.to_radians().sin_cos();
                for p in &mut pts {
                    let rx = p[0] * cs - p[1] * sn;
                    let ry = p[0] * sn + p[1] * cs;
                    *p = [center[0] + rx, center[1] + ry];
                }
                pts
            }
            Self::Polygon(ref pts) => pts.clone(),
        }
    }

    pub(super) fn translate(&self, dx: f64, dy: f64) -> Self {
        match *self {
            Self::Circle { center, radius } => {
                Self::Circle { center: [center[0] + dx, center[1] + dy], radius }
            }
            Self::RoundedRect { center, width, height, corner, turn_deg } => Self::RoundedRect {
                center: [center[0] + dx, center[1] + dy],
                width,
                height,
                corner,
                turn_deg,
            },
            Self::Polygon(ref pts) => {
                Self::Polygon(pts.iter().map(|&[x, y]| [x + dx, y + dy]).collect())
            }
        }
    }

    pub(super) fn rotate(&self, deg: f64) -> Self {
        let (sn, cs) = deg.to_radians().sin_cos();
        let rot = |[x, y]: [f64; 2]| [x * cs - y * sn, x * sn + y * cs];
        match *self {
            Self::Circle { center, radius } => Self::Circle { center: rot(center), radius },
            Self::RoundedRect { center, width, height, corner, turn_deg } => Self::RoundedRect {
                center: rot(center),
                width,
                height,
                corner,
                turn_deg: turn_deg + deg,
            },
            Self::Polygon(ref pts) => Self::Polygon(pts.iter().map(|&p| rot(p)).collect()),
        }
    }

    pub(super) fn transform(&self, f: impl Fn([f64; 2]) -> [f64; 2]) -> Self {
        Self::Polygon(self.to_polygon().into_iter().map(f).collect())
    }
}

#[derive(Clone, Debug)]
pub(super) struct Shape2D {
    pub(super) add_loops: Vec<Loop2D>,
    pub(super) sub_loops: Vec<Loop2D>,
}

impl Shape2D {
    pub(super) fn from_loop(pts: Vec<[f64; 2]>) -> Self {
        Self { add_loops: vec![Loop2D::Polygon(pts)], sub_loops: Vec::new() }
    }

    pub(super) fn from_circle(center: [f64; 2], radius: f64) -> Self {
        Self { add_loops: vec![Loop2D::Circle { center, radius }], sub_loops: Vec::new() }
    }

    pub(super) fn from_rounded_rect(
        center: [f64; 2],
        width: f64,
        height: f64,
        corner: f64,
        turn_deg: f64,
    ) -> Self {
        Self {
            add_loops: vec![Loop2D::RoundedRect { center, width, height, corner, turn_deg }],
            sub_loops: Vec::new(),
        }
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

    pub(super) fn translate(&self, dx: f64, dy: f64) -> Self {
        Self {
            add_loops: self.add_loops.iter().map(|l| l.translate(dx, dy)).collect(),
            sub_loops: self.sub_loops.iter().map(|l| l.translate(dx, dy)).collect(),
        }
    }

    pub(super) fn rotate(&self, deg: f64) -> Self {
        Self {
            add_loops: self.add_loops.iter().map(|l| l.rotate(deg)).collect(),
            sub_loops: self.sub_loops.iter().map(|l| l.rotate(deg)).collect(),
        }
    }

    pub(super) fn transform(&self, f: impl Fn([f64; 2]) -> [f64; 2]) -> Self {
        Self {
            add_loops: self.add_loops.iter().map(|l| l.transform(&f)).collect(),
            sub_loops: self.sub_loops.iter().map(|l| l.transform(&f)).collect(),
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
