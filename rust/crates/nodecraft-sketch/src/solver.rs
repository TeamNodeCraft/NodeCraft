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
            ConstraintKind::Distance { a, b, value }
                if a < pt_vars.len() && b < pt_vars.len() && value.is_finite() && value >= 0.0 =>
            {
                push_c(
                    &mut sys,
                    ScxConstraint::Distance { a: pt_vars[a], b: pt_vars[b], distance: value },
                    c_idx,
                );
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
}
