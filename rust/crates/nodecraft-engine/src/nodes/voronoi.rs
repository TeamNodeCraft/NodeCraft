//! Voronoi, honeycomb hex, and triangular lattice 2D pattern sketch generator.
//!
//! Produces a [`SketchOutput`] containing multiple disjoint closed loops
//! (convex polygons, optionally inset to form uniform structural ribs and
//! filleted with tangent circular arcs).

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::sketch::{Sketch, SketchPlane, Vec2, loop_polyline};
use crate::{Part, RequestIndex, SketchOutput};

/// Minimum surviving cell area (mm^2) after inset; smaller cells are dropped.
const MIN_CELL_AREA: f64 = 1.0e-2;

/// Number of polygon sides used to approximate circular boundaries.
const CIRCLE_BOUNDARY_SIDES: usize = 48;

/// Registered for the `pattern2d` (and legacy `voronoi`) contract ids.
pub(crate) struct Voronoi;

impl BuiltinNode for Voronoi {
    fn node_types(&self) -> &'static [&'static str] {
        &["pattern2d", "voronoi"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let boundary_sketch = ctx
            .input_part(&["boundary"])?
            .and_then(|part| super::first_curve("Pattern boundary", &part, ctx));
        let sketch_plane = ctx
            .input_part(&["plane"])?
            .as_deref()
            .and_then(Part::datum_plane)
            .map(datum_to_sketch_plane);
        let output = evaluate_pattern2d_sketch(
            node.values,
            boundary_sketch.as_ref(),
            sketch_plane.as_ref(),
            None,
        )?;
        let output = std::sync::Arc::new(output);
        ctx.publish_sketch(node, output.clone());
        Ok(Part::from_sketch(output))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Sketch
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        None
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(Vec::new())
    }
}

fn datum_to_sketch_plane(plane: nodecraft_exact::DatumPlane) -> SketchPlane {
    SketchPlane {
        origin: scx_num::vector3d::Point3::new(plane.origin[0], plane.origin[1], plane.origin[2]),
        x: scx_num::vector3d::Vec3::new(plane.x[0], plane.x[1], plane.x[2]),
        y: scx_num::vector3d::Vec3::new(plane.y[0], plane.y[1], plane.y[2]),
    }
}

/// Parse a JSON array of 2D points into `Vec<[f64; 2]>`.
///
/// Accepts both `[[x, y], ...]` (as injected by `resolve_dataflow_wires` from
/// `populate` / `script` / `valuelist` nodes) and `[{"x": ..., "y": ...}, ...]`.
#[must_use]
pub(crate) fn parse_points_value(v: &serde_json::Value) -> Option<Vec<[f64; 2]>> {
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
pub(crate) struct BoundaryRegion {
    pub(crate) outer: Vec<[f64; 2]>,
    pub(crate) holes: Vec<Vec<[f64; 2]>>,
    pub(crate) min: [f64; 2],
    pub(crate) max: [f64; 2],
    pub(crate) area: f64,
    convex_outer: Vec<[f64; 2]>,
}

impl BoundaryRegion {
    pub(crate) fn from_loops(
        mut outer: Vec<[f64; 2]>,
        mut holes: Vec<Vec<[f64; 2]>>,
    ) -> Option<Self> {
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
            if a < MIN_CELL_AREA {
                return false;
            }
            // Keep holes CCW for uniform edge-normal math.
            if polygon_signed_area(h) < 0.0 {
                h.reverse();
            }
            hole_area += a;
            true
        });
        let outer_area = polygon_signed_area(&outer).abs();
        let area = (outer_area - hole_area).max(MIN_CELL_AREA);
        let convex_outer = convex_hull_ccw(&outer);
        Some(Self { outer, holes, min, max, area, convex_outer })
    }

    pub(crate) fn from_sketch(sketch: &SketchOutput) -> Option<Self> {
        // Pick the largest-area profile as the boundary region (with its holes).
        let profile =
            sketch.profiles.iter().max_by(|a, b| a.area.abs().total_cmp(&b.area.abs()))?;
        let outer: Vec<[f64; 2]> =
            loop_polyline(&profile.region.outer, 0.25).into_iter().map(|v| [v.x, v.y]).collect();
        let holes: Vec<Vec<[f64; 2]>> = profile
            .region
            .holes
            .iter()
            .map(|hole| loop_polyline(hole, 0.25).into_iter().map(|v| [v.x, v.y]).collect())
            .collect();
        Self::from_loops(outer, holes)
    }

    fn from_fallback_values(values: &serde_json::Value) -> Self {
        let radius = read_num(values, "radius", 85.0).max(1.0e-3);
        let boundary_kind = values
            .get("boundary")
            .and_then(serde_json::Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        match boundary_kind.as_str() {
            "ring" => {
                let inner =
                    read_num(values, "innerRadius", radius * 0.35).clamp(0.0, radius * 0.95);
                let outer = regular_polygon(CIRCLE_BOUNDARY_SIDES, radius);
                let holes = if inner > 1.0e-3 {
                    vec![regular_polygon(CIRCLE_BOUNDARY_SIDES, inner)]
                } else {
                    Vec::new()
                };
                Self::from_loops(outer, holes).expect("valid ring fallback")
            }
            "rectangle" | "rect" => {
                let width = read_num(values, "width", radius * 2.0).max(1.0e-3);
                let height = read_num(values, "height", width).max(1.0e-3);
                let hw = width * 0.5;
                let hh = height * 0.5;
                Self::from_loops(vec![[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], Vec::new())
                    .expect("valid rect fallback")
            }
            _ => Self::from_loops(regular_polygon(CIRCLE_BOUNDARY_SIDES, radius), Vec::new())
                .expect("valid circle fallback"),
        }
    }

    pub(crate) fn center(&self) -> [f64; 2] {
        [0.5 * (self.min[0] + self.max[0]), 0.5 * (self.min[1] + self.max[1])]
    }

    pub(crate) fn contains(&self, p: [f64; 2]) -> bool {
        if p[0] < self.min[0] || p[0] > self.max[0] || p[1] < self.min[1] || p[1] > self.max[1] {
            return false;
        }
        point_in_polygon(p, &self.outer) && !self.holes.iter().any(|hole| point_in_polygon(p, hole))
    }

    /// Clip a convex cell to this arbitrary boundary region (outer minus holes),
    /// preserving convexity so downstream inset & corner rounding stay exact.
    fn clip_convex_cell(&self, cell: &[[f64; 2]], ref_pt: Option<[f64; 2]>) -> Vec<[f64; 2]> {
        let mut poly = clip_polygon_by_convex(cell, &self.convex_outer);
        if poly.len() < 3 {
            return Vec::new();
        }
        let anchor = ref_pt.unwrap_or_else(|| polygon_centroid(&poly));
        if !point_in_polygon(anchor, &self.outer) {
            return Vec::new();
        }
        // If outer is non-convex and any cell vertex escaped outside `outer`,
        // clip against the closest reflex edge of `outer` separating `anchor`
        // from that vertex.
        if self.convex_outer.len() < self.outer.len() {
            for _ in 0..4 {
                let Some(outside_v) =
                    poly.iter().copied().find(|&v| !point_in_polygon(v, &self.outer))
                else {
                    break;
                };
                if let Some((normal, d)) =
                    separating_edge_half_plane(&self.outer, anchor, outside_v)
                {
                    poly = clip_polygon_half_plane(&poly, normal, d);
                    if poly.len() < 3 {
                        return Vec::new();
                    }
                } else {
                    break;
                }
            }
            if !point_in_polygon(polygon_centroid(&poly), &self.outer) {
                return Vec::new();
            }
        }
        // Clip against every hole using the tangent half-plane at the hole's
        // closest boundary point to `anchor`.
        for hole in &self.holes {
            if point_in_polygon(anchor, hole) {
                return Vec::new();
            }
            let hc = polygon_centroid(hole);
            let mut best_pt = hole[0];
            let mut best_d2 = f64::INFINITY;
            for i in 0..hole.len() {
                let a = hole[i];
                let b = hole[(i + 1) % hole.len()];
                let q = closest_point_on_segment(anchor, a, b);
                let d2 = (q[0] - anchor[0]).powi(2) + (q[1] - anchor[1]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_pt = q;
                }
            }
            let dx = best_pt[0] - hc[0];
            let dy = best_pt[1] - hc[1];
            let len = dx.hypot(dy);
            if len > 1.0e-6 {
                // Keep points on the outside of the hole: dot(p - best_pt, u) >= 0
                // <=> dot(p, -u) <= -dot(best_pt, u).
                let ux = dx / len;
                let uy = dy / len;
                let d = -(best_pt[0] * ux + best_pt[1] * uy);
                poly = clip_polygon_half_plane(&poly, [-ux, -uy], d);
                if poly.len() < 3 {
                    return Vec::new();
                }
            }
        }
        if poly.len() >= 3 && self.contains(polygon_centroid(&poly)) { poly } else { Vec::new() }
    }
}

/// Evaluate a Pattern 2D (`voronoi`, `hex`, `tri`, `square`, `radial`) node
/// into a typed [`SketchOutput`], optionally clipped to an arbitrary `boundary`
/// sketch (with holes).
pub(crate) fn evaluate_pattern2d_sketch(
    values: &serde_json::Value,
    boundary_sketch: Option<&SketchOutput>,
    plane: Option<&SketchPlane>,
    incoming_points: Option<&[[f64; 2]]>,
) -> Result<SketchOutput, String> {
    let mode = read_str(values, "mode", "voronoi");
    let count = (read_num(values, "count", 24.0).round() as isize).clamp(1, 500) as usize;
    let seed = read_num(values, "seed", 42.0).round().max(0.0) as u64;
    let inset = read_num(values, "inset", 2.5).max(0.0);
    let corner_radius = read_num(values, "cornerRadius", 1.5).max(0.0);
    let cell_size_opt = values
        .get("cellSize")
        .and_then(serde_json::Value::as_f64)
        .filter(|v| v.is_finite() && *v > 1.0e-3);

    let boundary = boundary_sketch
        .and_then(BoundaryRegion::from_sketch)
        .unwrap_or_else(|| BoundaryRegion::from_fallback_values(values));

    let raw_cells: Vec<Vec<[f64; 2]>> = match mode.as_str() {
        "hex" | "honeycomb" | "hexagon" => generate_hex_cells(&boundary, count, cell_size_opt),
        "tri" | "triangle" | "triangular" => generate_tri_cells(&boundary, count, cell_size_opt),
        "square" | "grid" | "rect" => generate_square_cells(&boundary, count, cell_size_opt),
        "radial" | "polar" => generate_radial_cells(&boundary, count),
        _ => {
            let owned_points: Vec<[f64; 2]>;
            let seeds: &[[f64; 2]] = if let Some(pts) = incoming_points {
                pts
            } else if let Some(parsed) = values.get("points").and_then(parse_points_value) {
                owned_points = parsed;
                &owned_points
            } else {
                owned_points = default_seed_points(&boundary, count, seed);
                &owned_points
            };
            generate_voronoi_cells(seeds, &boundary)
        }
    };

    let mut sketch = Sketch::new();
    let mut cell_count = 0usize;
    for cell in raw_cells {
        let mut poly = clean_polygon(&cell, 1.0e-4);
        if poly.len() < 3 {
            continue;
        }
        if polygon_signed_area(&poly) < 0.0 {
            poly.reverse();
        }
        // Always enforce a microscopic separation (1e-3 mm) between adjacent
        // cells when `inset == 0` so `find_profiles` keeps every cell as an
        // independent closed profile (allowing downstream `Offset Curve` to
        // offset each cell cleanly without non-manifold shared vertices).
        let effective_inset = inset.max(1.0e-3);
        poly = inset_convex_polygon(&poly, effective_inset);
        poly = clean_polygon(&poly, 1.0e-4);
        if poly.len() < 3 || polygon_signed_area(&poly) < MIN_CELL_AREA {
            continue;
        }
        add_rounded_polygon_to_sketch(&mut sketch, &poly, corner_radius)?;
        cell_count += 1;
    }

    if cell_count == 0 {
        return Err("Pattern produced no valid cells (check inset or boundary size)".to_owned());
    }

    let mut output = SketchOutput::new(sketch);
    if let Some(bs) = boundary_sketch {
        output = output.with_affine(bs.matrix());
    } else if let Some(plane) = plane {
        let normal = plane.x.cross(plane.y);
        let matrix = nodecraft_exact::Affine3::from_linear_translation(
            [
                [plane.x.x, plane.y.x, normal.x],
                [plane.x.y, plane.y.y, normal.y],
                [plane.x.z, plane.y.z, normal.z],
            ],
            [plane.origin.x, plane.origin.y, plane.origin.z],
        );
        output = output.with_affine(matrix);
    }
    Ok(output)
}

/// Legacy entry point kept for existing tests.
#[cfg(test)]
pub(crate) fn evaluate_voronoi_sketch(
    values: &serde_json::Value,
    plane: Option<&SketchPlane>,
    incoming_points: Option<&[[f64; 2]]>,
) -> Result<SketchOutput, String> {
    evaluate_pattern2d_sketch(values, None, plane, incoming_points)
}

fn read_num(values: &serde_json::Value, key: &str, default: f64) -> f64 {
    values
        .get(key)
        .and_then(serde_json::Value::as_f64)
        .or_else(|| nodecraft_node_contract::resolve_number("voronoi", values, key))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn read_str(values: &serde_json::Value, key: &str, default: &str) -> String {
    values
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .or_else(|| {
            nodecraft_node_contract::resolve_choice("voronoi", values, key)
                .map(|c| c.to_ascii_lowercase())
        })
        .unwrap_or_else(|| default.to_owned())
}

fn regular_polygon(sides: usize, radius: f64) -> Vec<[f64; 2]> {
    (0..sides)
        .map(|i| {
            let theta = TAU * (i as f64) / (sides as f64);
            [radius * theta.cos(), radius * theta.sin()]
        })
        .collect()
}

/// Deterministic fallback seed generator when no `points` wire is attached.
fn default_seed_points(boundary: &BoundaryRegion, count: usize, seed: u64) -> Vec<[f64; 2]> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_f64 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let w = (boundary.max[0] - boundary.min[0]).max(1.0e-3);
    let h = (boundary.max[1] - boundary.min[1]).max(1.0e-3);
    let mut sample = || -> Option<[f64; 2]> {
        for _ in 0..64 {
            let p = [boundary.min[0] + next_f64() * w, boundary.min[1] + next_f64() * h];
            if boundary.contains(p) {
                return Some(p);
            }
        }
        None
    };

    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(count);
    for i in 0..count {
        let Some(first) = sample() else {
            break;
        };
        if i == 0 {
            pts.push(first);
            continue;
        }
        let candidates = (16 + i / 2).min(32);
        let mut best = first;
        let mut best_min_d2 = -1.0_f64;
        for _ in 0..candidates {
            let Some(cand) = sample() else {
                continue;
            };
            let mut min_d2 = f64::INFINITY;
            for &[px, py] in &pts {
                let d2 = (cand[0] - px).powi(2) + (cand[1] - py).powi(2);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            if min_d2 > best_min_d2 {
                best_min_d2 = min_d2;
                best = cand;
            }
        }
        pts.push(best);
    }
    pts
}

/// Exact half-plane convex polygon clipping Voronoi diagram.
fn generate_voronoi_cells(seeds: &[[f64; 2]], boundary: &BoundaryRegion) -> Vec<Vec<[f64; 2]>> {
    let mut unique: Vec<[f64; 2]> = Vec::with_capacity(seeds.len());
    for &p in seeds {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if unique.iter().all(|q| (p[0] - q[0]).hypot(p[1] - q[1]) > 1.0e-4) {
            unique.push(p);
        }
    }
    if unique.is_empty() {
        return Vec::new();
    }

    let mut cells = Vec::with_capacity(unique.len());
    for (i, &si) in unique.iter().enumerate() {
        let mut cell = boundary.convex_outer.clone();
        for (j, &sj) in unique.iter().enumerate() {
            if i == j {
                continue;
            }
            let nx = sj[0] - si[0];
            let ny = sj[1] - si[1];
            let mx = 0.5 * (si[0] + sj[0]);
            let my = 0.5 * (si[1] + sj[1]);
            let d = nx * mx + ny * my;
            cell = clip_polygon_half_plane(&cell, [nx, ny], d);
            if cell.len() < 3 {
                break;
            }
        }
        if cell.len() < 3 {
            continue;
        }
        let clipped = boundary.clip_convex_cell(&cell, Some(si));
        if clipped.len() >= 3 {
            cells.push(clipped);
        }
    }
    cells
}

/// Honeycomb hexagonal lattice clipped to the boundary.
fn generate_hex_cells(
    boundary: &BoundaryRegion,
    count: usize,
    cell_size: Option<f64>,
) -> Vec<Vec<[f64; 2]>> {
    let sqrt3 = 3.0_f64.sqrt();
    let spacing = cell_size
        .unwrap_or_else(|| (boundary.area / (count as f64 * (sqrt3 * 0.5))).sqrt())
        .max(1.0e-2);
    let r_hex = spacing / sqrt3;
    let dy = spacing * sqrt3 * 0.5;
    let [cx0, cy0] = boundary.center();
    let bx = 0.5 * (boundary.max[0] - boundary.min[0]);
    let by = 0.5 * (boundary.max[1] - boundary.min[1]);

    let ny = ((by + r_hex) / dy).ceil() as isize + 1;
    let nx = ((bx + r_hex) / spacing).ceil() as isize + 1;
    let mut cells = Vec::new();

    for row in -ny..=ny {
        let cy = cy0 + (row as f64) * dy;
        let x_shift = if row.rem_euclid(2) == 1 { spacing * 0.5 } else { 0.0 };
        for col in -nx..=nx {
            let cx = cx0 + (col as f64) * spacing + x_shift;
            let hex: Vec<[f64; 2]> = (0..6)
                .map(|k| {
                    let theta = (k as f64) * (PI / 3.0) + (PI / 6.0);
                    [cx + r_hex * theta.cos(), cy + r_hex * theta.sin()]
                })
                .collect();
            let clipped = boundary.clip_convex_cell(&hex, None);
            if clipped.len() >= 3 {
                cells.push(clipped);
            }
        }
    }
    cells
}

/// Equilateral triangular lattice clipped to the boundary.
fn generate_tri_cells(
    boundary: &BoundaryRegion,
    count: usize,
    cell_size: Option<f64>,
) -> Vec<Vec<[f64; 2]>> {
    let sqrt3 = 3.0_f64.sqrt();
    let side = cell_size
        .unwrap_or_else(|| (boundary.area / (count as f64 * (sqrt3 * 0.25))).sqrt())
        .max(1.0e-2);
    let h = side * sqrt3 * 0.5;
    let [cx0, cy0] = boundary.center();
    let bx = 0.5 * (boundary.max[0] - boundary.min[0]);
    let by = 0.5 * (boundary.max[1] - boundary.min[1]);

    let ny = ((by + h) / h).ceil() as isize + 1;
    let nx = ((bx + side) / side).ceil() as isize + 1;
    let mut cells = Vec::new();

    for row in -ny..=ny {
        let y0 = cy0 + (row as f64) * h;
        let y1 = y0 + h;
        let row_shift = if row.rem_euclid(2) == 1 { side * 0.5 } else { 0.0 };
        for col in -nx..=nx {
            let x0 = cx0 + (col as f64) * side + row_shift;
            let x1 = x0 + side;
            let xm = x0 + side * 0.5;
            let tris = [[[x0, y0], [x1, y0], [xm, y1]], [[x1, y0], [xm + side, y1], [xm, y1]]];
            for tri in tris {
                let clipped = boundary.clip_convex_cell(&tri, None);
                if clipped.len() >= 3 {
                    cells.push(clipped);
                }
            }
        }
    }
    cells
}

/// Square / rectangular grid clipped to the boundary.
fn generate_square_cells(
    boundary: &BoundaryRegion,
    count: usize,
    cell_size: Option<f64>,
) -> Vec<Vec<[f64; 2]>> {
    let side = cell_size.unwrap_or_else(|| (boundary.area / (count as f64)).sqrt()).max(1.0e-2);
    let [cx0, cy0] = boundary.center();
    let bx = 0.5 * (boundary.max[0] - boundary.min[0]);
    let by = 0.5 * (boundary.max[1] - boundary.min[1]);
    let nx = ((bx + side) / side).ceil() as isize + 1;
    let ny = ((by + side) / side).ceil() as isize + 1;
    let mut cells = Vec::new();
    for row in -ny..=ny {
        let y0 = cy0 + (row as f64) * side;
        let y1 = y0 + side;
        for col in -nx..=nx {
            let x0 = cx0 + (col as f64) * side;
            let x1 = x0 + side;
            let quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
            let clipped = boundary.clip_convex_cell(&quad, None);
            if clipped.len() >= 3 {
                cells.push(clipped);
            }
        }
    }
    cells
}

/// Radial / polar wedge grid clipped to the boundary.
fn generate_radial_cells(boundary: &BoundaryRegion, count: usize) -> Vec<Vec<[f64; 2]>> {
    let [cx0, cy0] = boundary.center();
    let max_r = boundary
        .outer
        .iter()
        .map(|&[x, y]| (x - cx0).hypot(y - cy0))
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let rings = ((count as f64 / 3.0).sqrt().round() as usize).clamp(2, 16);
    let sectors = ((count as f64 / rings as f64).round() as usize).clamp(4, 36);
    let dr = max_r / rings as f64;
    let dtheta = TAU / sectors as f64;
    let mut cells = Vec::new();
    for r_idx in 0..rings {
        let r0 = (r_idx as f64) * dr;
        let r1 = ((r_idx + 1) as f64) * dr;
        for s_idx in 0..sectors {
            let a0 = (s_idx as f64) * dtheta;
            let a1 = a0 + dtheta;
            let wedge = if r0 < 1.0e-4 {
                vec![
                    [cx0, cy0],
                    [cx0 + r1 * a0.cos(), cy0 + r1 * a0.sin()],
                    [cx0 + r1 * a1.cos(), cy0 + r1 * a1.sin()],
                ]
            } else {
                vec![
                    [cx0 + r0 * a0.cos(), cy0 + r0 * a0.sin()],
                    [cx0 + r1 * a0.cos(), cy0 + r1 * a0.sin()],
                    [cx0 + r1 * a1.cos(), cy0 + r1 * a1.sin()],
                    [cx0 + r0 * a1.cos(), cy0 + r0 * a1.sin()],
                ]
            };
            let clipped = boundary.clip_convex_cell(&wedge, None);
            if clipped.len() >= 3 {
                cells.push(clipped);
            }
        }
    }
    cells
}

pub(crate) fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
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

fn convex_hull_ccw(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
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

fn closest_point_on_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 < 1.0e-12 {
        return a;
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    [a[0] + dx * t, a[1] + dy * t]
}

fn separating_edge_half_plane(
    poly: &[[f64; 2]],
    inside_anchor: [f64; 2],
    outside_pt: [f64; 2],
) -> Option<([f64; 2], f64)> {
    let mut best: Option<(f64, [f64; 2], f64)> = None;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len < 1.0e-7 {
            continue;
        }
        let nx = dy / len;
        let ny = -dx / len;
        let d = nx * a[0] + ny * a[1];
        let da = nx * inside_anchor[0] + ny * inside_anchor[1] - d;
        let do_ = nx * outside_pt[0] + ny * outside_pt[1] - d;
        if da <= 1.0e-6 && do_ > 1.0e-6 {
            let q = closest_point_on_segment(outside_pt, a, b);
            let dist2 = (q[0] - outside_pt[0]).powi(2) + (q[1] - outside_pt[1]).powi(2);
            if best.is_none_or(|(bd, _, _)| dist2 < bd) {
                best = Some((dist2, [nx, ny], d));
            }
        }
    }
    best.map(|(_, n, d)| (n, d))
}

/// Clip `poly` to the half-plane `dot(p, normal) <= d`.
fn clip_polygon_half_plane(poly: &[[f64; 2]], normal: [f64; 2], d: f64) -> Vec<[f64; 2]> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 1);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let da = a[0] * normal[0] + a[1] * normal[1] - d;
        let db = b[0] * normal[0] + b[1] * normal[1] - d;
        let a_in = da <= 1.0e-9;
        let b_in = db <= 1.0e-9;
        if a_in {
            out.push(a);
        }
        if a_in != b_in {
            let denom = da - db;
            if denom.abs() > 1.0e-15 {
                let t = (da / denom).clamp(0.0, 1.0);
                out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            }
        }
    }
    out
}

/// Clip `subject` by a CCW convex polygon `clip`.
fn clip_polygon_by_convex(subject: &[[f64; 2]], clip: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut poly = subject.to_vec();
    let m = clip.len();
    for i in 0..m {
        if poly.len() < 3 {
            return Vec::new();
        }
        let a = clip[i];
        let b = clip[(i + 1) % m];
        // Outward normal for CCW edge a -> b is (dy, -dx).
        let nx = b[1] - a[1];
        let ny = -(b[0] - a[0]);
        let d = nx * a[0] + ny * a[1];
        poly = clip_polygon_half_plane(&poly, [nx, ny], d);
    }
    poly
}

/// Exact inward offset of a CCW convex polygon by `inset` mm via shifted edge
/// half-plane intersection.
pub(crate) fn inset_convex_polygon(poly: &[[f64; 2]], inset: f64) -> Vec<[f64; 2]> {
    let mut out = poly.to_vec();
    let n = poly.len();
    for i in 0..n {
        if out.len() < 3 {
            return Vec::new();
        }
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = dx.hypot(dy);
        if len <= 1.0e-9 {
            continue;
        }
        let nx = dy / len;
        let ny = -dx / len;
        let d = nx * a[0] + ny * a[1] - inset;
        out = clip_polygon_half_plane(&out, [nx, ny], d);
    }
    out
}

pub(crate) fn polygon_signed_area(poly: &[[f64; 2]]) -> f64 {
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

fn polygon_centroid(poly: &[[f64; 2]]) -> [f64; 2] {
    if poly.is_empty() {
        return [0.0, 0.0];
    }
    let inv = 1.0 / (poly.len() as f64);
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &[x, y] in poly {
        cx += x;
        cy += y;
    }
    [cx * inv, cy * inv]
}

/// Remove consecutive near-duplicate and near-collinear vertices.
pub(crate) fn clean_polygon(poly: &[[f64; 2]], tol: f64) -> Vec<[f64; 2]> {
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
        let cross = (e1[0] * e2[1] - e1[1] * e2[0]) / (l1 * l2);
        let dot = (e1[0] * e2[0] + e1[1] * e2[1]) / (l1 * l2);
        // Drop redundant collinear vertices pointing in the same direction.
        if cross.abs() < 1.0e-5 && dot > 0.0 {
            continue;
        }
        out.push(curr);
    }
    out
}

/// Append a closed polygon to `sketch`, optionally rounding every corner with
/// tangent circular arcs clamped to 45% of adjacent edge length so arcs never
/// overlap or self-intersect.
pub(crate) fn add_rounded_polygon_to_sketch(
    sketch: &mut Sketch,
    poly: &[[f64; 2]],
    corner_radius: f64,
) -> Result<(), String> {
    let n = poly.len();
    if n < 3 {
        return Ok(());
    }

    if corner_radius <= 1.0e-5 {
        let mut pts = Vec::with_capacity(n);
        for &[x, y] in poly {
            pts.push(
                sketch
                    .add_point(Vec2::new(x, y), None)
                    .map_err(|e| format!("pattern point: {e}"))?,
            );
        }
        for i in 0..n {
            sketch
                .add_line_pts(pts[i], pts[(i + 1) % n], None)
                .map_err(|e| format!("pattern line: {e}"))?;
        }
        return Ok(());
    }

    // Per-corner entry point index, exit point index, and optional arc center.
    struct CornerSpec {
        entry_idx: usize,
        exit_idx: usize,
    }

    let mut corners: Vec<CornerSpec> = Vec::with_capacity(n);

    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];

        let to_prev = Vec2::new(prev[0] - curr[0], prev[1] - curr[1]);
        let to_next = Vec2::new(next[0] - curr[0], next[1] - curr[1]);
        let len_prev = to_prev.length();
        let len_next = to_next.length();

        let rounded = if len_prev > 1.0e-4 && len_next > 1.0e-4 {
            let u_prev = Vec2::new(to_prev.x / len_prev, to_prev.y / len_prev);
            let u_next = Vec2::new(to_next.x / len_next, to_next.y / len_next);
            let cos_theta = u_prev.dot(u_next).clamp(-1.0, 1.0);
            let half_theta = 0.5 * cos_theta.acos();
            let tan_half = half_theta.tan();
            let sin_half = half_theta.sin();

            if half_theta > 1.0e-3 && half_theta < FRAC_PI_2 - 1.0e-3 && tan_half > 1.0e-6 {
                let d_max = 0.45 * len_prev.min(len_next);
                let d = (corner_radius / tan_half).min(d_max);
                let r_eff = d * tan_half;
                let bisector = (u_prev + u_next).normalized();
                if let Some(b) = bisector
                    && r_eff > 1.0e-4
                    && d > 1.0e-4
                {
                    let v = Vec2::new(curr[0], curr[1]);
                    let t1 = v + u_prev * d;
                    let t2 = v + u_next * d;
                    let center = v + b * (r_eff / sin_half);
                    Some((t1, t2, center))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some((t1, t2, center)) = rounded {
            let idx_t1 = sketch.add_point(t1, None).map_err(|e| format!("fillet t1: {e}"))?;
            let idx_t2 = sketch.add_point(t2, None).map_err(|e| format!("fillet t2: {e}"))?;
            // CurveKind::Arc always sweeps CCW from `a` to `b`; pick order so
            // the arc is always the short (< pi) fillet between t1 and t2.
            let cross = (t1 - center).cross(t2 - center);
            if cross >= 0.0 {
                sketch
                    .add_arc(center, t1, t2, [None, Some(idx_t1), Some(idx_t2)], None)
                    .map_err(|e| format!("fillet arc: {e}"))?;
            } else {
                sketch
                    .add_arc(center, t2, t1, [None, Some(idx_t2), Some(idx_t1)], None)
                    .map_err(|e| format!("fillet arc: {e}"))?;
            }
            corners.push(CornerSpec { entry_idx: idx_t1, exit_idx: idx_t2 });
        } else {
            let idx = sketch
                .add_point(Vec2::new(curr[0], curr[1]), None)
                .map_err(|e| format!("corner point: {e}"))?;
            corners.push(CornerSpec { entry_idx: idx, exit_idx: idx });
        }
    }

    for i in 0..n {
        let a = corners[i].exit_idx;
        let b = corners[(i + 1) % n].entry_idx;
        if a != b {
            let pa = sketch.point(a).unwrap_or(Vec2::ZERO);
            let pb = sketch.point(b).unwrap_or(Vec2::ZERO);
            if pa.dist(pb) > 1.0e-5 {
                sketch.add_line_pts(a, b, None).map_err(|e| format!("pattern edge: {e}"))?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn voronoi_generates_multiple_disjoint_closed_profiles() {
        let values = json!({
            "mode": "voronoi",
            "boundary": "circle",
            "radius": 40.0,
            "count": 16,
            "seed": 11,
            "inset": 1.5,
            "cornerRadius": 0.0
        });
        let out = evaluate_voronoi_sketch(&values, None, None).expect("voronoi sketch");
        assert!(
            out.profiles.len() >= 12,
            "expected >= 12 Voronoi cell profiles, got {}",
            out.profiles.len()
        );
        for profile in &out.profiles {
            assert!(profile.area >= MIN_CELL_AREA, "degenerate cell area {}", profile.area);
            assert!(profile.region.holes.is_empty(), "cells should be disjoint, not nested holes");
        }
    }

    #[test]
    fn voronoi_accepts_wired_points_and_corner_radius() {
        let pts = json!([[-20.0, -20.0], [20.0, -20.0], [20.0, 20.0], [-20.0, 20.0], [0.0, 0.0]]);
        let parsed = parse_points_value(&pts).expect("parsed points");
        assert_eq!(parsed.len(), 5);

        let values = json!({
            "mode": "voronoi",
            "boundary": "rectangle",
            "width": 80.0,
            "height": 80.0,
            "points": pts,
            "inset": 2.0,
            "cornerRadius": 3.0
        });
        let out = evaluate_voronoi_sketch(&values, None, None).expect("rounded voronoi");
        assert_eq!(out.profiles.len(), 5, "expected 5 rounded cells");
        // Verify tangent arcs were emitted into the closed profiles.
        let arc_count: usize = out
            .profiles
            .iter()
            .flat_map(|p| &p.region.outer.segs)
            .filter(|seg| matches!(seg, crate::sketch::Seg2::Arc { .. }))
            .count();
        assert!(arc_count >= 15, "expected rounded corner arcs, got {arc_count}");
    }

    #[test]
    fn hex_and_tri_patterns_clip_to_circle_and_ring() {
        let hex_vals = json!({
            "mode": "hex",
            "boundary": "circle",
            "radius": 40.0,
            "count": 20,
            "inset": 1.0,
            "cornerRadius": 1.5
        });
        let hex_out = evaluate_voronoi_sketch(&hex_vals, None, None).expect("hex sketch");
        assert!(
            hex_out.profiles.len() >= 10,
            "expected >= 10 hex cells, got {}",
            hex_out.profiles.len()
        );

        let tri_vals = json!({
            "mode": "tri",
            "boundary": "ring",
            "radius": 45.0,
            "innerRadius": 18.0,
            "count": 24,
            "inset": 1.0,
            "cornerRadius": 1.0
        });
        let tri_out = evaluate_voronoi_sketch(&tri_vals, None, None).expect("tri sketch");
        assert!(
            tri_out.profiles.len() >= 10,
            "expected >= 10 tri cells, got {}",
            tri_out.profiles.len()
        );
    }

    #[test]
    fn voronoi_applies_sketch_plane_transform() {
        let values = json!({
            "mode": "voronoi",
            "boundary": "rectangle",
            "width": 40.0,
            "height": 40.0,
            "count": 4,
            "seed": 3,
            "inset": 1.0
        });
        let plane = SketchPlane {
            origin: scx_num::vector3d::Point3::new(10.0, 20.0, 30.0),
            x: scx_num::vector3d::Vec3::new(1.0, 0.0, 0.0),
            y: scx_num::vector3d::Vec3::new(0.0, 1.0, 0.0),
        };
        let out = evaluate_voronoi_sketch(&values, Some(&plane), None).expect("voronoi on plane");
        let p = out.point(0.0, 0.0);
        assert!(
            (p[0] - 10.0).abs() < 1e-9 && (p[1] - 20.0).abs() < 1e-9 && (p[2] - 30.0).abs() < 1e-9
        );
    }

    #[test]
    fn pattern2d_clips_to_arbitrary_boundary_sketch_with_hole_and_supports_square_radial() {
        // Build an arbitrary rectangular boundary sketch (100x80) with a circular
        // inner hole (R=15) at the origin.
        let mut boundary_sketch = Sketch::new();
        let rect = [[-50.0, -40.0], [50.0, -40.0], [50.0, 40.0], [-50.0, 40.0]];
        add_rounded_polygon_to_sketch(&mut boundary_sketch, &rect, 0.0).expect("outer rect");
        let hole: Vec<[f64; 2]> = regular_polygon(24, 15.0).into_iter().rev().collect();
        add_rounded_polygon_to_sketch(&mut boundary_sketch, &hole, 0.0).expect("inner hole");
        let boundary_out = SketchOutput::new(boundary_sketch);

        for mode in ["voronoi", "square", "radial"] {
            let vals = json!({
                "mode": mode,
                "count": 24,
                "seed": 5,
                "inset": 1.0,
                "cornerRadius": 0.5
            });
            let out = evaluate_pattern2d_sketch(&vals, Some(&boundary_out), None, None)
                .unwrap_or_else(|e| panic!("{mode} failed: {e}"));
            assert!(
                out.profiles.len() >= 8,
                "{mode} expected >= 8 cells inside boundary, got {}",
                out.profiles.len()
            );
            // No cell centroid should land inside the R=15 inner hole.
            for profile in &out.profiles {
                let pts: Vec<[f64; 2]> = loop_polyline(&profile.region.outer, 0.25)
                    .into_iter()
                    .map(|v| [v.x, v.y])
                    .collect();
                let c = polygon_centroid(&pts);
                assert!(
                    c[0].hypot(c[1]) >= 14.5,
                    "{mode} cell centroid {:?} landed inside inner hole",
                    c
                );
            }
        }
    }
}
