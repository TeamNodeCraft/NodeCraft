use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

/// Largest coordinate or dimension value (mm) a sketch accepts.
pub const MAX_COORD: f64 = 1e9;

/// Maximum number of control/fit points accepted on a single spline curve.
pub const MAX_SPLINE_POINTS: usize = 256;

/// 2D sketch point/vector with `scx_num::vector2d` conversions and JSON
/// layout `{"x": f64, "y": f64}` matching existing `.nodecraft` sketches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[must_use]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    #[must_use]
    pub fn length(self) -> f64 {
        self.x.hypot(self.y)
    }

    #[must_use]
    pub fn length_sq(self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    #[must_use]
    pub fn dist(self, other: Self) -> f64 {
        (self - other).length()
    }

    #[must_use]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y
    }

    #[must_use]
    pub fn cross(self, other: Self) -> f64 {
        self.x * other.y - self.y * other.x
    }

    #[must_use]
    pub fn normalized(self) -> Option<Self> {
        let len = self.length();
        (len > 1.0e-12 && len.is_finite()).then_some(Self::new(self.x / len, self.y / len))
    }

    #[must_use]
    pub const fn to_scx_point(self) -> scx_num::vector2d::Point2 {
        scx_num::vector2d::Point2::new(self.x, self.y)
    }

    #[must_use]
    pub const fn from_scx_point(p: scx_num::vector2d::Point2) -> Self {
        Self { x: p.x, y: p.y }
    }
}

impl Add for Vec2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl AddAssign for Vec2 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl Sub for Vec2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl SubAssign for Vec2 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl Mul<f64> for Vec2 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl Mul<Vec2> for f64 {
    type Output = Vec2;
    fn mul(self, rhs: Vec2) -> Vec2 {
        Vec2::new(self * rhs.x, self * rhs.y)
    }
}

impl Neg for Vec2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

impl From<scx_num::vector2d::Point2> for Vec2 {
    fn from(p: scx_num::vector2d::Point2) -> Self {
        Self::new(p.x, p.y)
    }
}

impl From<Vec2> for scx_num::vector2d::Point2 {
    fn from(v: Vec2) -> Self {
        Self::new(v.x, v.y)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SketchError {
    Unknown(String),
    WrongKind(String, String),
    Duplicate(String),
    Invalid(String),
}

impl fmt::Display for SketchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(id) => write!(f, "unknown sketch entity `{id}`"),
            Self::WrongKind(id, why) => write!(f, "`{id}` is the wrong kind of entity: {why}"),
            Self::Duplicate(id) => write!(f, "duplicate id `{id}`"),
            Self::Invalid(msg) => write!(f, "invalid value: {msg}"),
        }
    }
}

impl std::error::Error for SketchError {}

pub type Result<T> = std::result::Result<T, SketchError>;

pub(crate) fn in_range(p: Vec2) -> bool {
    p.is_finite() && p.x.abs() < MAX_COORD && p.y.abs() < MAX_COORD
}

pub(crate) fn radius_in_range(r: f64) -> bool {
    r.is_finite() && r > 1.0e-9 && r < MAX_COORD
}

/// A sketch point. `fixed` points are constants for the solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SPoint {
    pub id: String,
    pub pos: Vec2,
    #[serde(default)]
    pub fixed: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub construction: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CurveKind {
    Line {
        a: usize,
        b: usize,
    },
    Circle {
        c: usize,
        r: f64,
    },
    Arc {
        c: usize,
        a: usize,
        b: usize,
    },
    Ellipse {
        c: usize,
        m: usize,
        r: f64,
    },
    Spline {
        pts: Vec<usize>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        control: bool,
        #[serde(default = "default_degree")]
        degree: u8,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        periodic: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        nurbs: Option<crate::nurbs::Nurbs>,
    },
}

fn default_degree() -> u8 {
    3
}

impl CurveKind {
    #[must_use]
    pub fn point_ids(&self) -> Vec<usize> {
        match self {
            Self::Line { a, b } => vec![*a, *b],
            Self::Circle { c, .. } => vec![*c],
            Self::Arc { c, a, b } => vec![*c, *a, *b],
            Self::Ellipse { c, m, .. } => vec![*c, *m],
            Self::Spline { pts, .. } => pts.clone(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SketchView {
    #[serde(default)]
    pub hide_constraints: bool,
    #[serde(default)]
    pub hide_dimensions: bool,
    #[serde(default)]
    pub hide_points: bool,
    #[serde(default)]
    pub no_snap: bool,
    #[serde(default)]
    pub hide_projected: bool,
    #[serde(default)]
    pub hide_construction: bool,
    #[serde(default)]
    pub slice: bool,
    #[serde(default)]
    pub three_d: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Curve {
    pub id: String,
    pub kind: CurveKind,
    #[serde(default)]
    pub construction: bool,
    #[serde(default)]
    pub centerline: bool,
    #[serde(default)]
    pub infinite: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
}

impl<'de> Deserialize<'de> for Curve {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Nested {
            id: String,
            kind: CurveKind,
            #[serde(default)]
            construction: bool,
            #[serde(default)]
            centerline: bool,
            #[serde(default)]
            infinite: bool,
            #[serde(default)]
            link: Option<String>,
        }
        #[derive(Deserialize)]
        struct Flat {
            id: String,
            #[serde(flatten)]
            kind: CurveKind,
            #[serde(default)]
            construction: bool,
            #[serde(default)]
            centerline: bool,
            #[serde(default)]
            infinite: bool,
            #[serde(default)]
            link: Option<String>,
        }
        let value = serde_json::Value::deserialize(deserializer)?;
        if value.get("kind").is_some() {
            let n: Nested = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
            Ok(Self {
                id: n.id,
                kind: n.kind,
                construction: n.construction,
                centerline: n.centerline,
                infinite: n.infinite,
                link: n.link,
            })
        } else {
            let f: Flat = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
            Ok(Self {
                id: f.id,
                kind: f.kind,
                construction: f.construction,
                centerline: f.centerline,
                infinite: f.infinite,
                link: f.link,
            })
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ConstraintKind {
    Coincident {
        a: usize,
        b: usize,
    },
    Horizontal {
        l: usize,
    },
    Vertical {
        l: usize,
    },
    HorizontalPoints {
        a: usize,
        b: usize,
    },
    VerticalPoints {
        a: usize,
        b: usize,
    },
    Parallel {
        a: usize,
        b: usize,
    },
    Perpendicular {
        a: usize,
        b: usize,
    },
    Equal {
        a: usize,
        b: usize,
    },
    Tangent {
        a: usize,
        b: usize,
    },
    Concentric {
        a: usize,
        b: usize,
    },
    Collinear {
        a: usize,
        b: usize,
    },
    Length {
        l: usize,
        value: f64,
    },
    Radius {
        c: usize,
        value: f64,
    },
    Diameter {
        c: usize,
        value: f64,
    },
    Fix {
        p: usize,
    },
    Distance {
        a: usize,
        b: usize,
        value: f64,
    },
    DistanceX {
        a: usize,
        b: usize,
        value: f64,
    },
    DistanceY {
        a: usize,
        b: usize,
        value: f64,
    },
    /// Angle between lines `a` and `b` in degrees (counter-clockwise from `a` to `b`).
    Angle {
        a: usize,
        b: usize,
        value: f64,
    },
    Midpoint {
        p: usize,
        l: usize,
    },
    PointOnLine {
        p: usize,
        l: usize,
    },
    PointOnCircle {
        p: usize,
        c: usize,
    },
    Symmetric {
        a: usize,
        b: usize,
        line: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Constraint {
    pub id: String,
    pub kind: ConstraintKind,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub driven: bool,
}

impl<'de> Deserialize<'de> for Constraint {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Nested {
            id: String,
            kind: ConstraintKind,
            #[serde(default)]
            driven: bool,
        }
        #[derive(Deserialize)]
        struct Flat {
            id: String,
            #[serde(flatten)]
            kind: ConstraintKind,
            #[serde(default)]
            driven: bool,
        }
        let value = serde_json::Value::deserialize(deserializer)?;
        if value.get("kind").is_some() {
            let n: Nested = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
            Ok(Self { id: n.id, kind: n.kind, driven: n.driven })
        } else {
            let f: Flat = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
            Ok(Self { id: f.id, kind: f.kind, driven: f.driven })
        }
    }
}

/// 2D parametric sketch document (JSON-compatible with existing `.nodecraft` files).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sketch {
    #[serde(default)]
    pub points: Vec<SPoint>,
    #[serde(default)]
    pub curves: Vec<Curve>,
    #[serde(default)]
    pub constraints: Vec<Constraint>,
    #[serde(default)]
    pub view: SketchView,
}

impl Default for Sketch {
    fn default() -> Self {
        Self::new()
    }
}

impl Sketch {
    #[must_use]
    pub fn new() -> Self {
        Self {
            points: vec![SPoint {
                id: "origin".to_owned(),
                pos: Vec2::ZERO,
                fixed: true,
                construction: false,
            }],
            curves: Vec::new(),
            constraints: Vec::new(),
            view: SketchView::default(),
        }
    }

    #[must_use]
    pub fn point(&self, index: usize) -> Option<Vec2> {
        self.points.get(index).map(|p| p.pos)
    }

    fn next_id(&self, prefix: &str) -> String {
        let mut n = match prefix {
            "p" => self.points.len() + 1,
            "c" => self.curves.len() + 1,
            _ => self.constraints.len() + 1,
        };
        loop {
            let candidate = format!("{prefix}{n}");
            let taken = self.points.iter().any(|p| p.id == candidate)
                || self.curves.iter().any(|c| c.id == candidate)
                || self.constraints.iter().any(|c| c.id == candidate);
            if !taken {
                return candidate;
            }
            n += 1;
        }
    }

    pub fn add_point(&mut self, pos: Vec2, id: Option<&str>) -> Result<usize> {
        if !in_range(pos) {
            return Err(SketchError::Invalid("point coordinates must be finite".into()));
        }
        let id = match id {
            Some(name) => {
                if self.points.iter().any(|p| p.id == name) {
                    return Err(SketchError::Duplicate(name.to_owned()));
                }
                name.to_owned()
            }
            None => self.next_id("p"),
        };
        let index = self.points.len();
        self.points.push(SPoint { id, pos, fixed: false, construction: false });
        Ok(index)
    }

    /// Reuse an existing point within `snap` mm or add a new one.
    pub fn add_or_snap_point(&mut self, pos: Vec2, snap: f64) -> Result<usize> {
        if let Some(idx) = self.points.iter().position(|p| p.pos.dist(pos) <= snap) {
            return Ok(idx);
        }
        self.add_point(pos, None)
    }

    pub fn add_curve(&mut self, kind: CurveKind, id: Option<&str>) -> Result<usize> {
        for pid in kind.point_ids() {
            if pid >= self.points.len() {
                return Err(SketchError::Unknown(format!("point:{pid}")));
            }
        }
        match &kind {
            CurveKind::Circle { r, .. } | CurveKind::Ellipse { r, .. } if !radius_in_range(*r) => {
                return Err(SketchError::Invalid("radius must be positive and finite".into()));
            }
            CurveKind::Spline { pts, .. } if pts.len() < 2 => {
                return Err(SketchError::Invalid("spline needs at least 2 points".into()));
            }
            CurveKind::Spline { pts, .. } if pts.len() > MAX_SPLINE_POINTS => {
                return Err(SketchError::Invalid(format!(
                    "spline exceeds {MAX_SPLINE_POINTS} points"
                )));
            }
            CurveKind::Spline { pts, control, degree, periodic, nurbs: Some(nurbs) } => {
                if !*control || *periodic {
                    return Err(SketchError::Invalid(
                        "only an open control spline may carry explicit knots/weights".into(),
                    ));
                }
                nurbs.check(pts.len(), *degree)?;
            }
            _ => {}
        }
        let id = match id {
            Some(name) => {
                if self.curves.iter().any(|c| c.id == name) {
                    return Err(SketchError::Duplicate(name.to_owned()));
                }
                name.to_owned()
            }
            None => self.next_id("c"),
        };
        let index = self.curves.len();
        self.curves.push(Curve {
            id,
            kind,
            construction: false,
            centerline: false,
            infinite: false,
            link: None,
        });
        Ok(index)
    }

    pub fn add_line_pts(&mut self, a: usize, b: usize, id: Option<&str>) -> Result<usize> {
        if a == b {
            return Err(SketchError::Invalid("line endpoints must be distinct".into()));
        }
        self.add_curve(CurveKind::Line { a, b }, id)
    }

    pub fn add_line(
        &mut self,
        a: Vec2,
        b: Vec2,
        pt_a_id: Option<&str>,
        pt_b_id: Option<&str>,
        id: Option<&str>,
    ) -> Result<usize> {
        let pa = self.add_point(a, pt_a_id)?;
        let pb = self.add_point(b, pt_b_id)?;
        self.add_line_pts(pa, pb, id)
    }

    pub fn add_circle(
        &mut self,
        center: Vec2,
        radius: f64,
        pt_id: Option<&str>,
        id: Option<&str>,
    ) -> Result<usize> {
        if !radius_in_range(radius) {
            return Err(SketchError::Invalid("circle radius must be positive".into()));
        }
        let c = self.add_point(center, pt_id)?;
        self.add_curve(CurveKind::Circle { c, r: radius }, id)
    }

    pub fn add_arc(
        &mut self,
        center: Vec2,
        start: Vec2,
        end: Vec2,
        reuse_pts: [Option<usize>; 3],
        id: Option<&str>,
    ) -> Result<usize> {
        let r = center.dist(start);
        if !radius_in_range(r) {
            return Err(SketchError::Invalid("arc radius must be positive".into()));
        }
        let c = match reuse_pts[0] {
            Some(idx) => idx,
            None => self.add_point(center, None)?,
        };
        let a = match reuse_pts[1] {
            Some(idx) => idx,
            None => self.add_point(start, None)?,
        };
        let b = match reuse_pts[2] {
            Some(idx) => idx,
            None => self.add_point(end, None)?,
        };
        self.add_curve(CurveKind::Arc { c, a, b }, id)
    }

    pub fn add_ellipse(
        &mut self,
        center: Vec2,
        major_end: Vec2,
        minor_radius: f64,
        id: Option<&str>,
    ) -> Result<usize> {
        if !radius_in_range(center.dist(major_end)) || !radius_in_range(minor_radius) {
            return Err(SketchError::Invalid("ellipse axes must be positive".into()));
        }
        let c = self.add_point(center, None)?;
        let m = self.add_point(major_end, None)?;
        self.add_curve(CurveKind::Ellipse { c, m, r: minor_radius }, id)
    }

    pub fn add_polygon(&mut self, center: Vec2, vertex: Vec2, sides: usize) -> Result<Vec<usize>> {
        if sides < 3 {
            return Err(SketchError::Invalid("polygon needs at least 3 sides".into()));
        }
        let r = center.dist(vertex);
        if !radius_in_range(r) {
            return Err(SketchError::Invalid("polygon radius must be positive".into()));
        }
        let base_angle = (vertex.y - center.y).atan2(vertex.x - center.x);
        let mut pts = Vec::with_capacity(sides);
        for i in 0..sides {
            let theta = base_angle + std::f64::consts::TAU * (i as f64) / (sides as f64);
            let pos = Vec2::new(center.x + r * theta.cos(), center.y + r * theta.sin());
            pts.push(self.add_point(pos, None)?);
        }
        let mut lines = Vec::with_capacity(sides);
        for i in 0..sides {
            lines.push(self.add_line_pts(pts[i], pts[(i + 1) % sides], None)?);
        }
        Ok(lines)
    }

    pub fn add_fit_spline(&mut self, pts: &[Vec2], closed: bool) -> Option<usize> {
        if pts.len() < 2 || pts.len() > MAX_SPLINE_POINTS || !pts.iter().all(|&p| in_range(p)) {
            return None;
        }
        let mut pt_ids = Vec::with_capacity(pts.len());
        for &p in pts {
            pt_ids.push(self.add_point(p, None).ok()?);
        }
        self.add_curve(
            CurveKind::Spline {
                pts: pt_ids,
                control: false,
                degree: 3,
                periodic: closed,
                nurbs: None,
            },
            None,
        )
        .ok()
    }

    pub fn add_control_spline(&mut self, pts: &[Vec2], degree: usize) -> Option<usize> {
        let n = pts.len();
        if n < 2
            || n > MAX_SPLINE_POINTS
            || degree == 0
            || degree > scx_profile::MAX_BEZIER_DEGREE
            || !pts.iter().all(|&p| in_range(p))
        {
            return None;
        }
        let d = degree.min(n - 1);
        let spans = n - d;
        let mut knots = Vec::with_capacity(n + d + 1);
        knots.extend(std::iter::repeat_n(0.0, d + 1));
        for i in 1..spans {
            knots.push((i as f64) / (spans as f64));
        }
        knots.extend(std::iter::repeat_n(1.0, d + 1));
        let nurbs = crate::nurbs::Nurbs { knots, weights: Vec::new() };
        nurbs.check(n, d as u8).ok()?;

        let mut pt_ids = Vec::with_capacity(n);
        for &p in pts {
            pt_ids.push(self.add_point(p, None).ok()?);
        }
        self.add_curve(
            CurveKind::Spline {
                pts: pt_ids,
                control: true,
                degree: d as u8,
                periodic: false,
                nurbs: Some(nurbs),
            },
            None,
        )
        .ok()
    }

    pub fn add_constraint(&mut self, kind: ConstraintKind, id: Option<&str>) -> Result<usize> {
        let id = match id {
            Some(name) => {
                if self.constraints.iter().any(|c| c.id == name) {
                    return Err(SketchError::Duplicate(name.to_owned()));
                }
                name.to_owned()
            }
            None => self.next_id("k"),
        };
        let index = self.constraints.len();
        self.constraints.push(Constraint { id, kind, driven: false });
        Ok(index)
    }

    /// Add an automatic constraint if no equivalent constraint already exists
    /// and the sketch remains solvable. Rolls back the constraint and restores
    /// geometry if solving fails.
    pub fn try_add_auto_constraint(&mut self, kind: ConstraintKind) -> bool {
        if self.constraints.iter().any(|c| constraints_equivalent(&c.kind, &kind)) {
            return false;
        }
        let saved_points = self.points.clone();
        let saved_curves = self.curves.clone();
        if self.add_constraint(kind, None).is_err() {
            return false;
        }
        let report = crate::solver::solve(self);
        if report.status == crate::solver::SolveStatus::Failed {
            self.constraints.pop();
            self.points = saved_points;
            self.curves = saved_curves;
            return false;
        }
        true
    }

    /// Sample curve `curve_index` into a polyline (2D points in sketch space).
    #[must_use]
    pub fn polyline(&self, curve_index: usize) -> Vec<Vec2> {
        crate::profiles::sample_curve(self, curve_index, 48)
    }

    /// Delete a curve by index and remap all remaining curve indices in constraints.
    pub fn remove_curve(&mut self, curve_index: usize) -> bool {
        if curve_index >= self.curves.len() {
            return false;
        }
        self.curves.remove(curve_index);
        let remap = |idx: usize| -> Option<usize> {
            if idx == curve_index {
                None
            } else if idx > curve_index {
                Some(idx - 1)
            } else {
                Some(idx)
            }
        };
        let mut kept = Vec::with_capacity(self.constraints.len());
        for mut constraint in std::mem::take(&mut self.constraints) {
            let mapped = match constraint.kind {
                ConstraintKind::Coincident { a, b } => Some(ConstraintKind::Coincident { a, b }),
                ConstraintKind::HorizontalPoints { a, b } => {
                    Some(ConstraintKind::HorizontalPoints { a, b })
                }
                ConstraintKind::VerticalPoints { a, b } => {
                    Some(ConstraintKind::VerticalPoints { a, b })
                }
                ConstraintKind::Fix { p } => Some(ConstraintKind::Fix { p }),
                ConstraintKind::Distance { a, b, value } => {
                    Some(ConstraintKind::Distance { a, b, value })
                }
                ConstraintKind::DistanceX { a, b, value } => {
                    Some(ConstraintKind::DistanceX { a, b, value })
                }
                ConstraintKind::DistanceY { a, b, value } => {
                    Some(ConstraintKind::DistanceY { a, b, value })
                }
                ConstraintKind::Horizontal { l } => {
                    remap(l).map(|l| ConstraintKind::Horizontal { l })
                }
                ConstraintKind::Vertical { l } => remap(l).map(|l| ConstraintKind::Vertical { l }),
                ConstraintKind::Length { l, value } => {
                    remap(l).map(|l| ConstraintKind::Length { l, value })
                }
                ConstraintKind::Radius { c, value } => {
                    remap(c).map(|c| ConstraintKind::Radius { c, value })
                }
                ConstraintKind::Diameter { c, value } => {
                    remap(c).map(|c| ConstraintKind::Diameter { c, value })
                }
                ConstraintKind::Parallel { a, b } => {
                    remap(a).zip(remap(b)).map(|(a, b)| ConstraintKind::Parallel { a, b })
                }
                ConstraintKind::Perpendicular { a, b } => {
                    remap(a).zip(remap(b)).map(|(a, b)| ConstraintKind::Perpendicular { a, b })
                }
                ConstraintKind::Equal { a, b } => {
                    remap(a).zip(remap(b)).map(|(a, b)| ConstraintKind::Equal { a, b })
                }
                ConstraintKind::Tangent { a, b } => {
                    remap(a).zip(remap(b)).map(|(a, b)| ConstraintKind::Tangent { a, b })
                }
                ConstraintKind::Concentric { a, b } => {
                    remap(a).zip(remap(b)).map(|(a, b)| ConstraintKind::Concentric { a, b })
                }
                ConstraintKind::Collinear { a, b } => {
                    remap(a).zip(remap(b)).map(|(a, b)| ConstraintKind::Collinear { a, b })
                }
                ConstraintKind::Angle { a, b, value } => {
                    remap(a).zip(remap(b)).map(|(a, b)| ConstraintKind::Angle { a, b, value })
                }
                ConstraintKind::Midpoint { p, l } => {
                    remap(l).map(|l| ConstraintKind::Midpoint { p, l })
                }
                ConstraintKind::PointOnLine { p, l } => {
                    remap(l).map(|l| ConstraintKind::PointOnLine { p, l })
                }
                ConstraintKind::PointOnCircle { p, c } => {
                    remap(c).map(|c| ConstraintKind::PointOnCircle { p, c })
                }
                ConstraintKind::Symmetric { a, b, line } => {
                    remap(line).map(|line| ConstraintKind::Symmetric { a, b, line })
                }
            };
            if let Some(kind) = mapped {
                constraint.kind = kind;
                kept.push(constraint);
            }
        }
        self.constraints = kept;
        true
    }

    /// Remove multiple curves by index (in any order).
    pub fn remove_curves(&mut self, indices: &[usize]) {
        let mut sorted: Vec<usize> = indices.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        for idx in sorted.into_iter().rev() {
            self.remove_curve(idx);
        }
    }

    /// Remove multiple non-origin points by index and any curves/constraints
    /// referencing them, remapping remaining point indices.
    pub fn remove_points(&mut self, indices: &[usize]) {
        let mut to_remove: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&i| self.points.get(i).is_some_and(|p| p.id != "origin"))
            .collect();
        to_remove.sort_unstable();
        to_remove.dedup();
        if to_remove.is_empty() {
            return;
        }
        // First remove any curves referencing a deleted point.
        let bad_curves: Vec<usize> = self
            .curves
            .iter()
            .enumerate()
            .filter(|(_, c)| c.kind.point_ids().iter().any(|pid| to_remove.contains(pid)))
            .map(|(i, _)| i)
            .collect();
        self.remove_curves(&bad_curves);

        // Build old -> new point index map.
        let mut map = vec![None; self.points.len()];
        let mut new_points = Vec::with_capacity(self.points.len());
        for (old_i, pt) in std::mem::take(&mut self.points).into_iter().enumerate() {
            if !to_remove.contains(&old_i) {
                map[old_i] = Some(new_points.len());
                new_points.push(pt);
            }
        }
        self.points = new_points;

        // Remap remaining curve point indices.
        for curve in &mut self.curves {
            match &mut curve.kind {
                CurveKind::Line { a, b } => {
                    *a = map[*a].unwrap_or(*a);
                    *b = map[*b].unwrap_or(*b);
                }
                CurveKind::Circle { c, .. } => {
                    *c = map[*c].unwrap_or(*c);
                }
                CurveKind::Arc { c, a, b } => {
                    *c = map[*c].unwrap_or(*c);
                    *a = map[*a].unwrap_or(*a);
                    *b = map[*b].unwrap_or(*b);
                }
                CurveKind::Ellipse { c, m, .. } => {
                    *c = map[*c].unwrap_or(*c);
                    *m = map[*m].unwrap_or(*m);
                }
                CurveKind::Spline { pts, .. } => {
                    for p in pts.iter_mut() {
                        *p = map[*p].unwrap_or(*p);
                    }
                }
            }
        }

        // Remap or drop point-referencing constraints.
        let mut kept = Vec::with_capacity(self.constraints.len());
        for mut c in std::mem::take(&mut self.constraints) {
            let mapped = match c.kind {
                ConstraintKind::Coincident { a, b } => map
                    .get(a)
                    .copied()
                    .flatten()
                    .zip(map.get(b).copied().flatten())
                    .map(|(a, b)| ConstraintKind::Coincident { a, b }),
                ConstraintKind::HorizontalPoints { a, b } => map
                    .get(a)
                    .copied()
                    .flatten()
                    .zip(map.get(b).copied().flatten())
                    .map(|(a, b)| ConstraintKind::HorizontalPoints { a, b }),
                ConstraintKind::VerticalPoints { a, b } => map
                    .get(a)
                    .copied()
                    .flatten()
                    .zip(map.get(b).copied().flatten())
                    .map(|(a, b)| ConstraintKind::VerticalPoints { a, b }),
                ConstraintKind::Distance { a, b, value } => map
                    .get(a)
                    .copied()
                    .flatten()
                    .zip(map.get(b).copied().flatten())
                    .map(|(a, b)| ConstraintKind::Distance { a, b, value }),
                ConstraintKind::DistanceX { a, b, value } => map
                    .get(a)
                    .copied()
                    .flatten()
                    .zip(map.get(b).copied().flatten())
                    .map(|(a, b)| ConstraintKind::DistanceX { a, b, value }),
                ConstraintKind::DistanceY { a, b, value } => map
                    .get(a)
                    .copied()
                    .flatten()
                    .zip(map.get(b).copied().flatten())
                    .map(|(a, b)| ConstraintKind::DistanceY { a, b, value }),
                ConstraintKind::Fix { p } => {
                    map.get(p).copied().flatten().map(|p| ConstraintKind::Fix { p })
                }
                ConstraintKind::Midpoint { p, l } => {
                    map.get(p).copied().flatten().map(|p| ConstraintKind::Midpoint { p, l })
                }
                ConstraintKind::PointOnLine { p, l } => {
                    map.get(p).copied().flatten().map(|p| ConstraintKind::PointOnLine { p, l })
                }
                ConstraintKind::PointOnCircle { p, c } => {
                    map.get(p).copied().flatten().map(|p| ConstraintKind::PointOnCircle { p, c })
                }
                ConstraintKind::Symmetric { a, b, line } => map
                    .get(a)
                    .copied()
                    .flatten()
                    .zip(map.get(b).copied().flatten())
                    .map(|(a, b)| ConstraintKind::Symmetric { a, b, line }),
                other => Some(other),
            };
            if let Some(kind) = mapped {
                c.kind = kind;
                kept.push(c);
            }
        }
        self.constraints = kept;
    }
}

fn unordered_pair_eq(a0: usize, b0: usize, a1: usize, b1: usize) -> bool {
    (a0 == a1 && b0 == b1) || (a0 == b1 && b0 == a1)
}

fn constraints_equivalent(x: &ConstraintKind, y: &ConstraintKind) -> bool {
    const VAL_TOL: f64 = 1.0e-9;
    match (x, y) {
        (
            ConstraintKind::Coincident { a: a0, b: b0 },
            ConstraintKind::Coincident { a: a1, b: b1 },
        )
        | (
            ConstraintKind::HorizontalPoints { a: a0, b: b0 },
            ConstraintKind::HorizontalPoints { a: a1, b: b1 },
        )
        | (
            ConstraintKind::VerticalPoints { a: a0, b: b0 },
            ConstraintKind::VerticalPoints { a: a1, b: b1 },
        )
        | (ConstraintKind::Parallel { a: a0, b: b0 }, ConstraintKind::Parallel { a: a1, b: b1 })
        | (
            ConstraintKind::Perpendicular { a: a0, b: b0 },
            ConstraintKind::Perpendicular { a: a1, b: b1 },
        )
        | (ConstraintKind::Equal { a: a0, b: b0 }, ConstraintKind::Equal { a: a1, b: b1 })
        | (ConstraintKind::Tangent { a: a0, b: b0 }, ConstraintKind::Tangent { a: a1, b: b1 })
        | (
            ConstraintKind::Concentric { a: a0, b: b0 },
            ConstraintKind::Concentric { a: a1, b: b1 },
        )
        | (
            ConstraintKind::Collinear { a: a0, b: b0 },
            ConstraintKind::Collinear { a: a1, b: b1 },
        ) => unordered_pair_eq(*a0, *b0, *a1, *b1),
        (
            ConstraintKind::Symmetric { a: a0, b: b0, line: l0 },
            ConstraintKind::Symmetric { a: a1, b: b1, line: l1 },
        ) => l0 == l1 && unordered_pair_eq(*a0, *b0, *a1, *b1),
        (
            ConstraintKind::Distance { a: a0, b: b0, value: v0 },
            ConstraintKind::Distance { a: a1, b: b1, value: v1 },
        ) => unordered_pair_eq(*a0, *b0, *a1, *b1) && (v0 - v1).abs() <= VAL_TOL,
        (
            ConstraintKind::DistanceX { a: a0, b: b0, value: v0 },
            ConstraintKind::DistanceX { a: a1, b: b1, value: v1 },
        )
        | (
            ConstraintKind::DistanceY { a: a0, b: b0, value: v0 },
            ConstraintKind::DistanceY { a: a1, b: b1, value: v1 },
        )
        | (
            ConstraintKind::Angle { a: a0, b: b0, value: v0 },
            ConstraintKind::Angle { a: a1, b: b1, value: v1 },
        ) => a0 == a1 && b0 == b1 && (v0 - v1).abs() <= VAL_TOL,
        (
            ConstraintKind::Length { l: l0, value: v0 },
            ConstraintKind::Length { l: l1, value: v1 },
        ) => l0 == l1 && (v0 - v1).abs() <= VAL_TOL,
        (
            ConstraintKind::Radius { c: c0, value: v0 },
            ConstraintKind::Radius { c: c1, value: v1 },
        )
        | (
            ConstraintKind::Diameter { c: c0, value: v0 },
            ConstraintKind::Diameter { c: c1, value: v1 },
        ) => c0 == c1 && (v0 - v1).abs() <= VAL_TOL,
        _ => x == y,
    }
}
