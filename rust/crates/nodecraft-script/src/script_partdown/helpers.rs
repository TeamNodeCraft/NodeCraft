//! Pure 2D profile generators, vector math, and selector helpers for PartDown 2.

use std::f64::consts::PI;

use nodecraft_partdown::Expr;
use scx_num::vector3d::Point3;

use super::types::FaceSelection;

pub(super) fn collect_idents(expr: &Expr, out: &mut std::collections::HashSet<String>) {
    match expr {
        Expr::Ident(s) => {
            out.insert(s.clone());
        }
        Expr::List(items) => {
            for e in items {
                collect_idents(e, out);
            }
        }
        Expr::Unary { expr, .. } => collect_idents(expr, out),
        Expr::Binary { left, right, .. } => {
            collect_idents(left, out);
            collect_idents(right, out);
        }
        Expr::Member { object, .. } => collect_idents(object, out),
        Expr::Index { object, index } => {
            collect_idents(object, out);
            collect_idents(index, out);
        }
        Expr::Call { callee, args } => {
            collect_idents(callee, out);
            for a in args {
                collect_idents(&a.value, out);
            }
        }
        _ => {}
    }
}

pub(super) fn point_touches_sel(pt: Point3, sel: &FaceSelection) -> bool {
    let Some(b) = sel.feature_bounds else {
        return true;
    };
    let tol = 0.35;
    let in_box = pt.x >= b[0] - tol
        && pt.x <= b[3] + tol
        && pt.y >= b[1] - tol
        && pt.y <= b[4] + tol
        && pt.z >= b[2] - tol
        && pt.z <= b[5] + tol;
    if !in_box {
        return false;
    }
    match sel.dir.as_str() {
        "top" | "end" => (pt.z - b[5]).abs() < tol,
        "bottom" | "start" => (pt.z - b[2]).abs() < tol,
        "front" => (pt.y - b[1]).abs() < tol,
        "back" => (pt.y - b[4]).abs() < tol,
        "left" => (pt.x - b[0]).abs() < tol,
        "right" => (pt.x - b[3]).abs() < tol,
        _ => true,
    }
}

pub(super) fn thread_tap_drill_mm(spec: &str) -> f64 {
    match spec.trim().to_ascii_uppercase().as_str() {
        "M2" => 1.6,
        "M2.5" => 2.05,
        "M3" => 2.5,
        "M4" => 3.3,
        "M5" => 4.2,
        "M6" => 5.0,
        "M8" => 6.8,
        "M10" => 8.5,
        "M12" => 10.2,
        _ => 4.0,
    }
}

pub(super) fn make_rect_2d(w: f64, h: f64, corner: f64) -> Vec<[f64; 2]> {
    let hw = w * 0.5;
    let hh = h * 0.5;
    let r = corner.clamp(0.0, hw.min(hh) * 0.99);
    if r <= 1e-6 {
        return vec![[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]];
    }
    let mut pts = Vec::with_capacity(24);
    let corners = [
        (hw - r, -hh + r, -PI * 0.5, 0.0),
        (hw - r, hh - r, 0.0, PI * 0.5),
        (-hw + r, hh - r, PI * 0.5, PI),
        (-hw + r, -hh + r, PI, PI * 1.5),
    ];
    for (cx, cy, a0, a1) in corners {
        for s in 0..=5 {
            let a = a0 + (a1 - a0) * (s as f64 / 5.0);
            pts.push([cx + r * a.cos(), cy + r * a.sin()]);
        }
    }
    pts
}

pub(super) fn make_circle_2d(center: [f64; 2], r: f64, segs: usize) -> Vec<[f64; 2]> {
    (0..segs)
        .map(|i| {
            let a = 2.0 * PI * i as f64 / segs as f64;
            [center[0] + r * a.cos(), center[1] + r * a.sin()]
        })
        .collect()
}

pub(super) fn make_slot_2d(from: [f64; 2], to: [f64; 2], r0: f64, r1: f64) -> Vec<[f64; 2]> {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let ang = dy.atan2(dx);
    let mut pts = Vec::with_capacity(32);
    let segs = 12;
    for i in 0..=segs {
        let a = ang - PI * 0.5 + PI * (i as f64 / segs as f64);
        pts.push([to[0] + r1 * a.cos(), to[1] + r1 * a.sin()]);
    }
    for i in 0..=segs {
        let a = ang + PI * 0.5 + PI * (i as f64 / segs as f64);
        pts.push([from[0] + r0 * a.cos(), from[1] + r0 * a.sin()]);
    }
    pts
}

pub(super) fn make_gear_2d(teeth: usize, module: f64) -> Vec<[f64; 2]> {
    let r_pitch = 0.5 * module * teeth as f64;
    let r_tip = r_pitch + module;
    let r_root = (r_pitch - 1.25 * module).max(module * 0.5);
    let step = 2.0 * PI / teeth as f64;
    let mut pts = Vec::with_capacity(teeth * 4);
    for i in 0..teeth {
        let base = i as f64 * step;
        for (r, da) in [
            (r_root, -step * 0.28),
            (r_tip, -step * 0.16),
            (r_tip, step * 0.16),
            (r_root, step * 0.28),
        ] {
            let a = base + da;
            pts.push([r * a.cos(), r * a.sin()]);
        }
    }
    pts
}

pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub(super) fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-12 { None } else { Some([v[0] / len, v[1] / len, v[2] / len]) }
}
