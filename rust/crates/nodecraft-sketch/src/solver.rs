use crate::model::{ConstraintKind, CurveKind, Sketch};
use scx_num::budget::{Budget, Stop};
use scx_num::units::Resolution;
use scx_sketch::{
    CircleVar, Constraint as ScxConstraint, Contact, PointVar, Side, SolveError, System, Var,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveStatus {
    Solved,
    Underconstrained,
    Failed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SolveReport {
    pub status: SolveStatus,
    pub residual: f64,
    pub dof: usize,
    pub unmet: Vec<usize>,
}

/// Solve `sketch`'s constraints in place using `scx_sketch`'s Levenberg-Marquardt
/// solver with exact forward-mode Jacobians.
pub fn solve(sketch: &mut Sketch) -> SolveReport {
    if sketch.points.is_empty() && sketch.curves.is_empty() {
        return SolveReport {
            status: SolveStatus::Solved,
            residual: 0.0,
            dof: 0,
            unmet: Vec::new(),
        };
    }

    let mut fixed_points = vec![false; sketch.points.len()];
    for (idx, pt) in sketch.points.iter().enumerate() {
        if pt.fixed {
            fixed_points[idx] = true;
        }
    }
    for c in &sketch.constraints {
        if c.driven {
            continue;
        }
        if let ConstraintKind::Fix { p } = c.kind
            && p < fixed_points.len()
        {
            fixed_points[p] = true;
        }
    }

    let mut sys = System::new();
    let mut start: Vec<f64> = Vec::new();
    let mut pt_vars: Vec<PointVar> = Vec::with_capacity(sketch.points.len());

    for (idx, pt) in sketch.points.iter().enumerate() {
        let pv = if fixed_points[idx] { sys.fixed_point() } else { sys.point() };
        start.push(pt.pos.x);
        start.push(pt.pos.y);
        pt_vars.push(pv);
    }

    // Allocate a CircleVar (sharing the existing centre PointVar + a radius Var)
    // for every Circle and Arc curve.
    let mut constraint_map: Vec<Option<usize>> = Vec::new();
    let mut curve_circles: Vec<Option<(CircleVar, Var)>> = vec![None; sketch.curves.len()];
    for (idx, curve) in sketch.curves.iter().enumerate() {
        match curve.kind {
            CurveKind::Circle { c, r } if c < pt_vars.len() => {
                let radius_var = sys.var();
                start.push(r.max(1.0e-6));
                let cv = CircleVar { centre: pt_vars[c], radius: radius_var };
                curve_circles[idx] = Some((cv, radius_var));
            }
            CurveKind::Arc { c, a, b }
                if c < pt_vars.len() && a < pt_vars.len() && b < pt_vars.len() =>
            {
                let radius_var = sys.var();
                let r0 = sketch.points[c].pos.dist(sketch.points[a].pos).max(1.0e-6);
                start.push(r0);
                let cv = CircleVar { centre: pt_vars[c], radius: radius_var };
                if sys.add(ScxConstraint::OnCircle { p: pt_vars[a], circle: cv }).is_ok() {
                    constraint_map.push(None);
                }
                if sys.add(ScxConstraint::OnCircle { p: pt_vars[b], circle: cv }).is_ok() {
                    constraint_map.push(None);
                }
                curve_circles[idx] = Some((cv, radius_var));
            }
            _ => {}
        }
    }

    let line_pts = |curve_idx: usize| -> Option<(PointVar, PointVar)> {
        match sketch.curves.get(curve_idx)?.kind {
            CurveKind::Line { a, b } if a < pt_vars.len() && b < pt_vars.len() => {
                Some((pt_vars[a], pt_vars[b]))
            }
            _ => None,
        }
    };

    let curve_center = |curve_idx: usize| -> Option<PointVar> {
        match sketch.curves.get(curve_idx)?.kind {
            CurveKind::Circle { c, .. }
            | CurveKind::Arc { c, .. }
            | CurveKind::Ellipse { c, .. }
                if c < pt_vars.len() =>
            {
                Some(pt_vars[c])
            }
            _ => None,
        }
    };

    let mut push_c = |sys: &mut System, scx_c: ScxConstraint, sketch_idx: usize| {
        if sys.add(scx_c).is_ok() {
            constraint_map.push(Some(sketch_idx));
        }
    };

    for (c_idx, constraint) in sketch.constraints.iter().enumerate() {
        if constraint.driven {
            continue;
        }
        match constraint.kind {
            ConstraintKind::Fix { .. } => {}
            ConstraintKind::Coincident { a, b } if a < pt_vars.len() && b < pt_vars.len() => {
                push_c(&mut sys, ScxConstraint::Coincident { a: pt_vars[a], b: pt_vars[b] }, c_idx);
            }
            ConstraintKind::Horizontal { l } => {
                if let Some((a, b)) = line_pts(l) {
                    push_c(&mut sys, ScxConstraint::Horizontal { a, b }, c_idx);
                }
            }
            ConstraintKind::Vertical { l } => {
                if let Some((a, b)) = line_pts(l) {
                    push_c(&mut sys, ScxConstraint::Vertical { a, b }, c_idx);
                }
            }
            ConstraintKind::HorizontalPoints { a, b } if a < pt_vars.len() && b < pt_vars.len() => {
                push_c(&mut sys, ScxConstraint::Horizontal { a: pt_vars[a], b: pt_vars[b] }, c_idx);
            }
            ConstraintKind::VerticalPoints { a, b } if a < pt_vars.len() && b < pt_vars.len() => {
                push_c(&mut sys, ScxConstraint::Vertical { a: pt_vars[a], b: pt_vars[b] }, c_idx);
            }
            ConstraintKind::Parallel { a, b } => {
                if let (Some((a0, b0)), Some((a1, b1))) = (line_pts(a), line_pts(b)) {
                    push_c(&mut sys, ScxConstraint::Parallel { a0, b0, a1, b1 }, c_idx);
                }
            }
            ConstraintKind::Perpendicular { a, b } => {
                if let (Some((a0, b0)), Some((a1, b1))) = (line_pts(a), line_pts(b)) {
                    push_c(&mut sys, ScxConstraint::Perpendicular { a0, b0, a1, b1 }, c_idx);
                }
            }
            ConstraintKind::Equal { a, b } => {
                if let (Some((a0, b0)), Some((a1, b1))) = (line_pts(a), line_pts(b)) {
                    push_c(&mut sys, ScxConstraint::EqualLength { a0, b0, a1, b1 }, c_idx);
                } else if let (Some((ca, _)), Some((cb, _))) = (
                    curve_circles.get(a).copied().flatten(),
                    curve_circles.get(b).copied().flatten(),
                ) {
                    push_c(&mut sys, ScxConstraint::EqualRadius { a: ca, b: cb }, c_idx);
                }
            }
            ConstraintKind::Tangent { a, b } => {
                if let (Some((la, lb)), Some((circ, _))) =
                    (line_pts(a), curve_circles.get(b).copied().flatten())
                {
                    let side = tangent_side(sketch, a, b);
                    push_c(
                        &mut sys,
                        ScxConstraint::TangentLine { circle: circ, a: la, b: lb, side },
                        c_idx,
                    );
                } else if let (Some((circ, _)), Some((la, lb))) =
                    (curve_circles.get(a).copied().flatten(), line_pts(b))
                {
                    let side = tangent_side(sketch, b, a);
                    push_c(
                        &mut sys,
                        ScxConstraint::TangentLine { circle: circ, a: la, b: lb, side },
                        c_idx,
                    );
                } else if let (Some((ca, _)), Some((cb, _))) = (
                    curve_circles.get(a).copied().flatten(),
                    curve_circles.get(b).copied().flatten(),
                ) {
                    let contact = tangent_contact(sketch, a, b);
                    push_c(
                        &mut sys,
                        ScxConstraint::TangentCircles { a: ca, b: cb, contact },
                        c_idx,
                    );
                }
            }
            ConstraintKind::Concentric { a, b } => {
                if let (Some(ca), Some(cb)) = (curve_center(a), curve_center(b)) {
                    push_c(&mut sys, ScxConstraint::Coincident { a: ca, b: cb }, c_idx);
                }
            }
            ConstraintKind::Collinear { a, b } => {
                if let (Some((a0, b0)), Some((a1, b1))) = (line_pts(a), line_pts(b)) {
                    push_c(&mut sys, ScxConstraint::PointOnLine { p: a1, a: a0, b: b0 }, c_idx);
                    push_c(&mut sys, ScxConstraint::PointOnLine { p: b1, a: a0, b: b0 }, c_idx);
                }
            }
            ConstraintKind::Length { l, value } if value.is_finite() && value >= 0.0 => {
                if let Some((a, b)) = line_pts(l) {
                    push_c(&mut sys, ScxConstraint::Distance { a, b, distance: value }, c_idx);
                }
            }
            ConstraintKind::Radius { c, value } if value.is_finite() && value > 0.0 => {
                if let Some((circ, _)) = curve_circles.get(c).copied().flatten() {
                    push_c(&mut sys, ScxConstraint::Radius { circle: circ, radius: value }, c_idx);
                }
            }
            ConstraintKind::Diameter { c, value } if value.is_finite() && value > 0.0 => {
                if let Some((circ, _)) = curve_circles.get(c).copied().flatten() {
                    push_c(
                        &mut sys,
                        ScxConstraint::Radius { circle: circ, radius: value * 0.5 },
                        c_idx,
                    );
                }
            }
            ConstraintKind::Distance { a, b, value }
                if a < pt_vars.len() && b < pt_vars.len() && value.is_finite() && value >= 0.0 =>
            {
                push_c(
                    &mut sys,
                    ScxConstraint::Distance { a: pt_vars[a], b: pt_vars[b], distance: value },
                    c_idx,
                );
            }
            ConstraintKind::DistanceX { a, b, value }
                if a < pt_vars.len() && b < pt_vars.len() && value.is_finite() =>
            {
                push_c(
                    &mut sys,
                    ScxConstraint::HorizontalDistance {
                        a: pt_vars[a],
                        b: pt_vars[b],
                        distance: value,
                    },
                    c_idx,
                );
            }
            ConstraintKind::DistanceY { a, b, value }
                if a < pt_vars.len() && b < pt_vars.len() && value.is_finite() =>
            {
                push_c(
                    &mut sys,
                    ScxConstraint::VerticalDistance {
                        a: pt_vars[a],
                        b: pt_vars[b],
                        distance: value,
                    },
                    c_idx,
                );
            }
            ConstraintKind::Angle { a, b, value } if value.is_finite() => {
                if let (Some((a0, b0)), Some((a1, b1))) = (line_pts(a), line_pts(b)) {
                    push_c(
                        &mut sys,
                        ScxConstraint::Angle { a0, b0, a1, b1, angle: value.to_radians() },
                        c_idx,
                    );
                }
            }
            ConstraintKind::Midpoint { p, l } if p < pt_vars.len() => {
                if let Some((a, b)) = line_pts(l) {
                    push_c(&mut sys, ScxConstraint::Midpoint { m: pt_vars[p], a, b }, c_idx);
                }
            }
            ConstraintKind::PointOnLine { p, l } if p < pt_vars.len() => {
                if let Some((a, b)) = line_pts(l) {
                    push_c(&mut sys, ScxConstraint::PointOnLine { p: pt_vars[p], a, b }, c_idx);
                }
            }
            ConstraintKind::PointOnCircle { p, c } if p < pt_vars.len() => {
                if let Some((circ, _)) = curve_circles.get(c).copied().flatten() {
                    push_c(
                        &mut sys,
                        ScxConstraint::OnCircle { p: pt_vars[p], circle: circ },
                        c_idx,
                    );
                }
            }
            ConstraintKind::Symmetric { a, b, line } if a < pt_vars.len() && b < pt_vars.len() => {
                if let Some((la, lb)) = line_pts(line) {
                    push_c(
                        &mut sys,
                        ScxConstraint::Symmetric { p: pt_vars[a], q: pt_vars[b], a: la, b: lb },
                        c_idx,
                    );
                }
            }
            _ => {}
        }
    }

    let free_vars = (0..sys.len_vars())
        .filter(|&i| {
            // Count non-fixed scalar variables in the system.
            pt_vars.iter().any(|pv| {
                (pv.x.index() == i && !sys.is_fixed(pv.x))
                    || (pv.y.index() == i && !sys.is_fixed(pv.y))
            }) || curve_circles
                .iter()
                .flatten()
                .any(|(_, rv)| rv.index() == i && !sys.is_fixed(*rv))
        })
        .count();
    let constraint_rows: usize = sys
        .constraints()
        .iter()
        .map(|c| match c {
            ScxConstraint::Coincident { .. }
            | ScxConstraint::Midpoint { .. }
            | ScxConstraint::Symmetric { .. } => 2,
            _ => 1,
        })
        .sum();
    let dof = free_vars.saturating_sub(constraint_rows);

    if sys.constraints().is_empty() {
        return SolveReport {
            status: if dof == 0 { SolveStatus::Solved } else { SolveStatus::Underconstrained },
            residual: 0.0,
            dof,
            unmet: Vec::new(),
        };
    }

    let mut budget = Budget::new(20_000);
    let stop = Stop::new();
    match scx_sketch::solve(&sys, &start, Resolution::default(), &mut budget, &stop) {
        Ok(solved) => {
            apply_values(sketch, &pt_vars, &curve_circles, &solved.values);
            SolveReport {
                status: if dof == 0 { SolveStatus::Solved } else { SolveStatus::Underconstrained },
                residual: solved.residual,
                dof,
                unmet: Vec::new(),
            }
        }
        Err(SolveError::Inconsistent { best, residual, unmet, .. }) => {
            apply_values(sketch, &pt_vars, &curve_circles, &best);
            let unmet_indices = unmet
                .iter()
                .filter_map(|u| constraint_map.get(u.constraint.index()).copied().flatten())
                .collect();
            SolveReport { status: SolveStatus::Failed, residual, dof, unmet: unmet_indices }
        }
        Err(SolveError::Collapsed { best, .. }) => {
            apply_values(sketch, &pt_vars, &curve_circles, &best);
            SolveReport {
                status: SolveStatus::Failed,
                residual: f64::INFINITY,
                dof,
                unmet: Vec::new(),
            }
        }
        Err(_) => SolveReport {
            status: SolveStatus::Failed,
            residual: f64::INFINITY,
            dof,
            unmet: Vec::new(),
        },
    }
}

fn apply_values(
    sketch: &mut Sketch,
    pt_vars: &[PointVar],
    curve_circles: &[Option<(CircleVar, Var)>],
    values: &[f64],
) {
    for (pt, pv) in sketch.points.iter_mut().zip(pt_vars.iter()) {
        if let (Some(&x), Some(&y)) = (values.get(pv.x.index()), values.get(pv.y.index()))
            && x.is_finite()
            && y.is_finite()
        {
            pt.pos.x = x;
            pt.pos.y = y;
        }
    }
    for (curve, entry) in sketch.curves.iter_mut().zip(curve_circles.iter()) {
        if let (CurveKind::Circle { r, .. }, Some((_, rvar))) = (&mut curve.kind, entry)
            && let Some(&new_r) = values.get(rvar.index())
            && new_r.is_finite()
            && new_r > 1.0e-9
        {
            *r = new_r;
        }
    }
}

fn tangent_side(sketch: &Sketch, line_idx: usize, circle_idx: usize) -> Side {
    let Some(CurveKind::Line { a, b }) = sketch.curves.get(line_idx).map(|c| &c.kind) else {
        return Side::Left;
    };
    let center = match sketch.curves.get(circle_idx).map(|c| &c.kind) {
        Some(CurveKind::Circle { c, .. } | CurveKind::Arc { c, .. }) => *c,
        _ => return Side::Left,
    };
    let (Some(pa), Some(pb), Some(pc)) =
        (sketch.points.get(*a), sketch.points.get(*b), sketch.points.get(center))
    else {
        return Side::Left;
    };
    let cross = (pb.pos - pa.pos).cross(pc.pos - pa.pos);
    if cross >= 0.0 { Side::Left } else { Side::Right }
}

fn tangent_contact(sketch: &Sketch, a_idx: usize, b_idx: usize) -> Contact {
    let info = |idx: usize| -> Option<(crate::Vec2, f64)> {
        match sketch.curves.get(idx)?.kind {
            CurveKind::Circle { c, r } => Some((sketch.points.get(c)?.pos, r)),
            CurveKind::Arc { c, a, .. } => {
                let pc = sketch.points.get(c)?.pos;
                let pa = sketch.points.get(a)?.pos;
                Some((pc, pc.dist(pa)))
            }
            _ => None,
        }
    };
    let (Some((ca, ra)), Some((cb, rb))) = (info(a_idx), info(b_idx)) else {
        return Contact::Outside;
    };
    let d = ca.dist(cb);
    if d + rb < ra {
        Contact::BInsideA
    } else if d + ra < rb {
        Contact::AInsideB
    } else {
        Contact::Outside
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vec2;

    #[test]
    fn horizontal_and_length_solve_through_scx_sketch() {
        let mut sketch = Sketch::new();
        let a = sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let b = sketch.add_point(Vec2::new(12.0, 4.0), None).unwrap();
        let l = sketch.add_line_pts(a, b, None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: a }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Horizontal { l }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Length { l, value: 20.0 }, None).unwrap();

        let report = solve(&mut sketch);
        assert_eq!(report.status, SolveStatus::Solved);
        assert!((sketch.points[b].pos.x - 20.0).abs() < 1.0e-6);
        assert!(sketch.points[b].pos.y.abs() < 1.0e-6);
    }

    #[test]
    fn concentric_and_radius_solve_circles() {
        let mut sketch = Sketch::new();
        let c1 = sketch.add_circle(Vec2::new(0.0, 0.0), 10.0, None, None).unwrap();
        let c2 = sketch.add_circle(Vec2::new(3.0, 4.0), 5.0, None, None).unwrap();
        let center1 = match sketch.curves[c1].kind {
            CurveKind::Circle { c, .. } => c,
            _ => unreachable!(),
        };
        let center2 = match sketch.curves[c2].kind {
            CurveKind::Circle { c, .. } => c,
            _ => unreachable!(),
        };
        sketch.add_constraint(ConstraintKind::Fix { p: center1 }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Concentric { a: c1, b: c2 }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Radius { c: c2, value: 8.0 }, None).unwrap();

        let report = solve(&mut sketch);
        assert_eq!(report.status, SolveStatus::Underconstrained);
        assert_eq!(report.dof, 1);
        assert!(sketch.points[center2].pos.dist(Vec2::ZERO) < 1.0e-6);
        match sketch.curves[c2].kind {
            CurveKind::Circle { r, .. } => assert!((r - 8.0).abs() < 1.0e-6),
            _ => unreachable!(),
        }
    }

    #[test]
    fn arc_implicit_constraints_do_not_shift_unmet_indices() {
        let mut sketch = Sketch::new();
        let c = sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let a = sketch.add_point(Vec2::new(10.0, 0.0), None).unwrap();
        let b = sketch.add_point(Vec2::new(0.0, 10.0), None).unwrap();
        sketch.add_curve(CurveKind::Arc { c, a, b }, None).unwrap();
        let p0 = sketch.add_point(Vec2::new(20.0, 0.0), None).unwrap();
        let p1 = sketch.add_point(Vec2::new(30.0, 0.0), None).unwrap();
        let l = sketch.add_line_pts(p0, p1, None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: p0 }, None).unwrap(); // idx 0 (not in sys)
        sketch.add_constraint(ConstraintKind::Fix { p: p1 }, None).unwrap(); // idx 1 (not in sys)
        sketch.add_constraint(ConstraintKind::Length { l, value: 99.0 }, None).unwrap(); // idx 2 (inconsistent!)

        let report = solve(&mut sketch);
        assert_eq!(report.status, SolveStatus::Failed);
        assert_eq!(
            report.unmet,
            vec![2],
            "unmet index must point to the conflicting Length constraint (2), not shifted by arc OnCircle constraints"
        );
    }

    #[test]
    fn horizontal_and_vertical_points_constraints_solve() {
        let mut sketch = Sketch::new();
        let a = sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let b = sketch.add_point(Vec2::new(10.0, 3.0), None).unwrap();
        let c = sketch.add_point(Vec2::new(14.0, 8.0), None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: a }, None).unwrap();
        sketch.add_constraint(ConstraintKind::HorizontalPoints { a, b }, None).unwrap();
        sketch.add_constraint(ConstraintKind::VerticalPoints { a: b, b: c }, None).unwrap();

        let report = solve(&mut sketch);
        assert_ne!(report.status, SolveStatus::Failed);
        assert!((sketch.points[b].pos.y - sketch.points[a].pos.y).abs() < 1.0e-6);
        assert!((sketch.points[c].pos.x - sketch.points[b].pos.x).abs() < 1.0e-6);
    }

    #[test]
    fn point_on_circle_works_for_circle_and_arc() {
        let mut sketch = Sketch::new();
        let circ = sketch.add_circle(Vec2::new(0.0, 0.0), 10.0, None, None).unwrap();
        let cc = match sketch.curves[circ].kind {
            CurveKind::Circle { c, .. } => c,
            _ => unreachable!(),
        };
        let p = sketch.add_point(Vec2::new(12.0, 4.0), None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: cc }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Radius { c: circ, value: 10.0 }, None).unwrap();
        sketch.add_constraint(ConstraintKind::PointOnCircle { p, c: circ }, None).unwrap();

        let report = solve(&mut sketch);
        assert_ne!(report.status, SolveStatus::Failed);
        assert!((sketch.points[p].pos.dist(Vec2::ZERO) - 10.0).abs() < 1.0e-6);

        // Also verify PointOnCircle on CurveKind::Arc
        let mut sketch2 = Sketch::new();
        let ac = sketch2.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let aa = sketch2.add_point(Vec2::new(8.0, 0.0), None).unwrap();
        let ab = sketch2.add_point(Vec2::new(0.0, 8.0), None).unwrap();
        let arc = sketch2.add_curve(CurveKind::Arc { c: ac, a: aa, b: ab }, None).unwrap();
        let q = sketch2.add_point(Vec2::new(7.0, 7.0), None).unwrap();
        sketch2.add_constraint(ConstraintKind::Fix { p: ac }, None).unwrap();
        sketch2.add_constraint(ConstraintKind::Fix { p: aa }, None).unwrap();
        sketch2.add_constraint(ConstraintKind::PointOnCircle { p: q, c: arc }, None).unwrap();

        let report2 = solve(&mut sketch2);
        assert_ne!(report2.status, SolveStatus::Failed);
        assert!((sketch2.points[q].pos.dist(Vec2::ZERO) - 8.0).abs() < 1.0e-6);
    }

    #[test]
    fn symmetric_constraint_mirrors_point_across_line() {
        let mut sketch = Sketch::new();
        let l0 = sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let l1 = sketch.add_point(Vec2::new(0.0, 10.0), None).unwrap();
        let axis = sketch.add_line_pts(l0, l1, None).unwrap();
        let a = sketch.add_point(Vec2::new(5.0, 4.0), None).unwrap();
        let b = sketch.add_point(Vec2::new(-3.0, 6.0), None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: l0 }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: l1 }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: a }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Symmetric { a, b, line: axis }, None).unwrap();

        let report = solve(&mut sketch);
        assert_eq!(report.status, SolveStatus::Solved);
        assert!((sketch.points[b].pos.x + 5.0).abs() < 1.0e-6);
        assert!((sketch.points[b].pos.y - 4.0).abs() < 1.0e-6);
    }

    #[test]
    fn angle_distance_xy_and_diameter_solve() {
        let mut sketch = Sketch::new();
        let o = sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let x_end = sketch.add_point(Vec2::new(10.0, 0.0), None).unwrap();
        let ang_end = sketch.add_point(Vec2::new(8.0, 6.0), None).unwrap();
        let l1 = sketch.add_line_pts(o, x_end, None).unwrap();
        let l2 = sketch.add_line_pts(o, ang_end, None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: o }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: x_end }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Length { l: l2, value: 10.0 }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Angle { a: l1, b: l2, value: 60.0 }, None).unwrap();

        let p = sketch.add_point(Vec2::new(2.0, 2.0), None).unwrap();
        sketch.add_constraint(ConstraintKind::DistanceX { a: o, b: p, value: -7.5 }, None).unwrap();
        sketch.add_constraint(ConstraintKind::DistanceY { a: o, b: p, value: 4.25 }, None).unwrap();

        let circ = sketch.add_circle(Vec2::new(20.0, 20.0), 5.0, None, None).unwrap();
        sketch.add_constraint(ConstraintKind::Diameter { c: circ, value: 18.0 }, None).unwrap();

        let report = solve(&mut sketch);
        assert_ne!(report.status, SolveStatus::Failed);
        assert!((sketch.points[ang_end].pos.x - 5.0).abs() < 1.0e-5);
        assert!(
            (sketch.points[ang_end].pos.y - 10.0 * (60.0_f64.to_radians()).sin()).abs() < 1.0e-5
        );
        assert!((sketch.points[p].pos.x + 7.5).abs() < 1.0e-6);
        assert!((sketch.points[p].pos.y - 4.25).abs() < 1.0e-6);
        match sketch.curves[circ].kind {
            CurveKind::Circle { r, .. } => assert!((r - 9.0).abs() < 1.0e-6),
            _ => unreachable!(),
        }
    }

    #[test]
    fn driven_constraint_is_skipped_and_json_backwards_compatible() {
        let mut sketch = Sketch::new();
        let a = sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let b = sketch.add_point(Vec2::new(10.0, 0.0), None).unwrap();
        let l = sketch.add_line_pts(a, b, None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: a }, None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: b }, None).unwrap();
        let k = sketch.add_constraint(ConstraintKind::Length { l, value: 99.0 }, None).unwrap();
        sketch.constraints[k].driven = true;

        let report = solve(&mut sketch);
        assert_eq!(report.status, SolveStatus::Solved);
        assert!(report.unmet.is_empty());

        // Backwards-compatible deserialization without `driven` field.
        let legacy_json = r#"{"id":"k1","type":"horizontal","l":0}"#;
        let parsed: crate::Constraint = serde_json::from_str(legacy_json).unwrap();
        assert!(!parsed.driven);
        // Round-trip driven = true.
        let roundtrip: crate::Constraint =
            serde_json::from_str(&serde_json::to_string(&sketch.constraints[k]).unwrap()).unwrap();
        assert!(roundtrip.driven);
    }

    #[test]
    fn try_add_auto_constraint_deduplicates_and_rolls_back_on_conflict() {
        let mut sketch = Sketch::new();
        let a = sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let b = sketch.add_point(Vec2::new(10.0, 0.5), None).unwrap();
        let l = sketch.add_line_pts(a, b, None).unwrap();
        sketch.add_constraint(ConstraintKind::Fix { p: a }, None).unwrap();

        assert!(sketch.try_add_auto_constraint(ConstraintKind::Horizontal { l }));
        // Duplicate is rejected.
        assert!(!sketch.try_add_auto_constraint(ConstraintKind::Horizontal { l }));
        // Symmetric duplicate check on HorizontalPoints.
        assert!(sketch.try_add_auto_constraint(ConstraintKind::HorizontalPoints { a, b }));
        assert!(!sketch.try_add_auto_constraint(ConstraintKind::HorizontalPoints { a: b, b: a }));

        // Now fix b and try an inconsistent length -> must fail and roll back.
        sketch.add_constraint(ConstraintKind::Fix { p: b }, None).unwrap();
        let count_before = sketch.constraints.len();
        let pos_before = sketch.points[b].pos;
        assert!(!sketch.try_add_auto_constraint(ConstraintKind::Length { l, value: 50.0 }));
        assert_eq!(sketch.constraints.len(), count_before);
        assert_eq!(sketch.points[b].pos, pos_before);
    }

    #[test]
    fn fit_and_control_splines_create_valid_curves() {
        let mut sketch = Sketch::new();
        let pts =
            [Vec2::new(0.0, 0.0), Vec2::new(10.0, 5.0), Vec2::new(20.0, 0.0), Vec2::new(30.0, 5.0)];
        let fit = sketch.add_fit_spline(&pts, false).expect("fit spline");
        assert!(sketch.polyline(fit).len() > 4);
        let closed = sketch.add_fit_spline(&pts, true).expect("closed fit spline");
        assert!(matches!(sketch.curves[closed].kind, CurveKind::Spline { periodic: true, .. }));
        let ctrl = sketch.add_control_spline(&pts, 3).expect("control spline");
        assert!(matches!(
            sketch.curves[ctrl].kind,
            CurveKind::Spline { control: true, degree: 3, nurbs: Some(_), .. }
        ));
        assert!(sketch.polyline(ctrl).len() > 4);
        assert!(sketch.add_control_spline(&pts[..1], 3).is_none());
    }
}
