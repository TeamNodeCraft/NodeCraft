//! Pure 2D polygon boundary region helpers shared by `populate` and `pattern2d` / `voronoi`.

/// Minimum surviving polygon area (mm^2).
pub const MIN_REGION_AREA: f64 = 1.0e-2;

/// Parse a JSON array of 2D points into `Vec<[f64; 2]>`.
///
/// Accepts both `[[x, y], ...]` and `[{"x": ..., "y": ...}, ...]`.
#[must_use]
pub fn parse_points_value(v: &serde_json::Value) -> Option<Vec<[f64; 2]>> {
    let arr = v.as_array()?;
    let mut pts = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = if let Some(coords) = item.as_array() {
            if coords.len() >= 2 { Some([coords[0].as_f64()?, coords[1].as_f64()?]) } else { None }
        } else if let Some(obj) = item.as_object() {
            let x = obj.get("x").and_then(serde_json::Value::as_f64)?;
            let y = obj.get("y").and_then(serde_json::Value::as_f64)?;
            Some([x, y])
        } else {
            None
        };
        if let Some([x, y]) = pair
            && x.is_finite()
            && y.is_finite()
        {
            pts.push([x, y]);
        }
    }
    (!pts.is_empty()).then_some(pts)
}

/// Arbitrary 2D boundary region (CCW outer polygon + optional inner hole polygons).
#[derive(Clone, Debug)]
pub struct BoundaryRegion {
    pub outer: Vec<[f64; 2]>,
    pub holes: Vec<Vec<[f64; 2]>>,
    pub min: [f64; 2],
    pub max: [f64; 2],
    pub area: f64,
    pub convex_outer: Vec<[f64; 2]>,
}

impl BoundaryRegion {
    #[must_use]
    pub fn from_loops(mut outer: Vec<[f64; 2]>, mut holes: Vec<Vec<[f64; 2]>>) -> Option<Self> {
        outer = clean_polygon(&outer, 1.0e-4);
        if outer.len() < 3 {
            return None;
        }
        if polygon_signed_area(&outer) < 0.0 {
            outer.reverse();
        }
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        for &[x, y] in &outer {
            min[0] = min[0].min(x);
            min[1] = min[1].min(y);
            max[0] = max[0].max(x);
            max[1] = max[1].max(y);
        }
        let mut hole_area = 0.0;
        holes.retain_mut(|h| {
            *h = clean_polygon(h, 1.0e-4);
            if h.len() < 3 {
                return false;
            }
            let a = polygon_signed_area(h).abs();
            if a < MIN_REGION_AREA {
                return false;
            }
            if polygon_signed_area(h) < 0.0 {
                h.reverse();
            }
            hole_area += a;
            true
        });
        let outer_area = polygon_signed_area(&outer).abs();
        let area = (outer_area - hole_area).max(MIN_REGION_AREA);
        let convex_outer = convex_hull_ccw(&outer);
        Some(Self { outer, holes, min, max, area, convex_outer })
    }

    #[must_use]
    pub fn center(&self) -> [f64; 2] {
        [0.5 * (self.min[0] + self.max[0]), 0.5 * (self.min[1] + self.max[1])]
    }

    #[must_use]
    pub fn contains(&self, p: [f64; 2]) -> bool {
        if p[0] < self.min[0] || p[0] > self.max[0] || p[1] < self.min[1] || p[1] > self.max[1] {
            return false;
        }
        point_in_polygon(p, &self.outer) && !self.holes.iter().any(|hole| point_in_polygon(p, hole))
    }
}

/// Ray-casting point-in-polygon test.
#[must_use]
pub fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i][0];
        let yi = poly[i][1];
        let xj = poly[j][0];
        let yj = poly[j][1];
        if ((yi > p[1]) != (yj > p[1])) && (p[0] < (xj - xi) * (p[1] - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Andrew's monotone chain CCW convex hull.
#[must_use]
pub fn convex_hull_ccw(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).hypot(a[1] - b[1]) < 1.0e-7);
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Shoelace signed area of a 2D polygon (positive for CCW).
#[must_use]
pub fn polygon_signed_area(poly: &[[f64; 2]]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

/// Remove consecutive near-duplicate and near-collinear vertices.
#[must_use]
pub fn clean_polygon(poly: &[[f64; 2]], tol: f64) -> Vec<[f64; 2]> {
    let mut dedup: Vec<[f64; 2]> = Vec::with_capacity(poly.len());
    for &p in poly {
        if dedup.last().is_none_or(|&q| (p[0] - q[0]).hypot(p[1] - q[1]) > tol) {
            dedup.push(p);
        }
    }
    while dedup.len() > 1
        && (dedup[0][0] - dedup[dedup.len() - 1][0]).hypot(dedup[0][1] - dedup[dedup.len() - 1][1])
            <= tol
    {
        dedup.pop();
    }
    if dedup.len() < 3 {
        return dedup;
    }

    let mut out = Vec::with_capacity(dedup.len());
    let n = dedup.len();
    for i in 0..n {
        let prev = dedup[(i + n - 1) % n];
        let curr = dedup[i];
        let next = dedup[(i + 1) % n];
        let e1 = [curr[0] - prev[0], curr[1] - prev[1]];
        let e2 = [next[0] - curr[0], next[1] - curr[1]];
        let l1 = e1[0].hypot(e1[1]);
        let l2 = e2[0].hypot(e2[1]);
        if l1 <= tol || l2 <= tol {
            continue;
        }
        let cross = (e1[0] * e2[1] - e1[1] * e2[0]).abs();
        let dot = e1[0] * e2[0] + e1[1] * e2[1];
        if cross <= 1.0e-7 * l1 * l2 && dot > 0.0 {
            continue;
        }
        out.push(curr);
    }
    out
}
