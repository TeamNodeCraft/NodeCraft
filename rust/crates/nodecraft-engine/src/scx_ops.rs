//! Direct `scx` operation helpers used by `nodecraft-engine`.

use nodecraft_solidcore::{
    Brep, OpKind, ScxSession, SessionError, SolidBody, Validation, map_scx_error, validation,
};
use scx_boolean::BooleanOp;
use scx_brep::FaceId;
use scx_make::loft::{Loft, Section, StationEnds, loft, sweep_stations};
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_offset::Join;
use scx_planar::{Region, Segment};

fn apart(a: &SolidBody, b: &SolidBody) -> Result<bool, SessionError> {
    let ((alo, ahi), (blo, bhi)) = (a.bounds()?, b.bounds()?);
    let ta = 2.0 * a.brep().resolution().zone().mm();
    let tb = 2.0 * b.brep().resolution().zone().mm();
    Ok(!(alo[0] - ta <= bhi[0] + tb
        && blo[0] - tb <= ahi[0] + ta
        && alo[1] - ta <= bhi[1] + tb
        && blo[1] - tb <= ahi[1] + ta
        && alo[2] - ta <= bhi[2] + tb
        && blo[2] - tb <= ahi[2] + ta))
}

/// Boolean two solid bodies; `None` when the result is empty.
pub(crate) fn boolean_outcome(
    session: &mut ScxSession,
    a: &SolidBody,
    b: &SolidBody,
    op: BooleanOp,
) -> Result<Option<SolidBody>, SessionError> {
    if matches!(op, BooleanOp::Subtract | BooleanOp::Intersect) && apart(a, b)? {
        return Ok(match op {
            BooleanOp::Subtract => Some(a.clone()),
            _ => None,
        });
    }
    let done = session
        .with_cx(|cx| scx_boolean::boolean(a.brep().inner(), b.brep().inner(), op, cx))
        .map_err(|error| map_scx_error(OpKind::Boolean, error.kind(), &error))?;
    if done.body.faces().len() == 0 {
        return Ok(None);
    }
    let carried = a.brep().carry_changes(done.body, &done.changes, &[b.brep()]);
    let solid = SolidBody::from_result(carried, false);
    if validation() == Validation::EachStep {
        solid.prove()?;
    }
    Ok(Some(solid))
}

/// Union many solid bodies in one `scx_boolean::boolean_all` call.
pub(crate) fn union_all(
    session: &mut ScxSession,
    bodies: &[SolidBody],
) -> Result<SolidBody, SessionError> {
    let Some((first, rest)) = bodies.split_first() else {
        return Err(SessionError::Invalid("union_all requires at least one body".to_owned()));
    };
    if rest.is_empty() {
        return Ok(first.clone());
    }
    let rest_inners: Vec<&scx_brep::Brep> = rest.iter().map(|s| s.brep().inner()).collect();
    let rest_wraps: Vec<&Brep> = rest.iter().map(SolidBody::brep).collect();
    let done = session
        .with_cx(|cx| {
            scx_boolean::boolean_all(first.brep().inner(), &rest_inners, BooleanOp::Union, cx)
        })
        .map_err(|error| map_scx_error(OpKind::Boolean, error.kind(), &error))?;
    let carried = first.brep().carry_changes(done.body, &done.changes, &rest_wraps);
    let solid = SolidBody::from_result(carried, false);
    if validation() == Validation::EachStep {
        solid.prove()?;
    }
    Ok(solid)
}

/// Subtract many tool bodies from `target` in one `scx_boolean::boolean_all` call.
///
/// Returns `Ok(None)` when the subtraction removes the entire target body.
pub(crate) fn subtract_all(
    session: &mut ScxSession,
    target: &SolidBody,
    tools: &[SolidBody],
) -> Result<Option<SolidBody>, SessionError> {
    if tools.is_empty() {
        return Ok(Some(target.clone()));
    }
    let tool_inners: Vec<&scx_brep::Brep> = tools.iter().map(|s| s.brep().inner()).collect();
    let tool_wraps: Vec<&Brep> = tools.iter().map(SolidBody::brep).collect();
    let done = session
        .with_cx(|cx| {
            scx_boolean::boolean_all(target.brep().inner(), &tool_inners, BooleanOp::Subtract, cx)
        })
        .map_err(|error| map_scx_error(OpKind::Boolean, error.kind(), &error))?;
    if done.body.faces().len() == 0 {
        return Ok(None);
    }
    let carried = target.brep().carry_changes(done.body, &done.changes, &tool_wraps);
    let solid = SolidBody::from_result(carried, false);
    if validation() == Validation::EachStep {
        solid.prove()?;
    }
    Ok(Some(solid))
}

/// N-ary list Boolean directly over `scx_boolean::boolean_all`.
pub(crate) fn boolean_lists(
    session: &mut ScxSession,
    a: &[SolidBody],
    b: &[SolidBody],
    op: BooleanOp,
) -> Result<Vec<SolidBody>, SessionError> {
    if a.is_empty() {
        return Ok(Vec::new());
    }
    let mut results = Vec::new();
    match op {
        BooleanOp::Union => {
            let mut all = Vec::with_capacity(a.len() + b.len());
            all.extend_from_slice(a);
            all.extend_from_slice(b);
            results.push(union_all(session, &all)?);
        }
        BooleanOp::Subtract => {
            for target in a {
                if let Some(solid) = subtract_all(session, target, b)? {
                    results.push(solid);
                }
            }
        }
        BooleanOp::Intersect => {
            for target in a {
                for tool in b {
                    if let Some(hit) = boolean_outcome(session, target, tool, BooleanOp::Intersect)?
                    {
                        results.push(hit);
                    }
                }
            }
        }
    }
    Ok(results)
}

/// Shell a solid by `signed_thickness` (positive outward, negative inward), leaving `open` faces out.
pub(crate) fn shell_body(
    session: &mut ScxSession,
    body: &SolidBody,
    open: &[FaceId],
    signed_thickness: f64,
) -> Result<Brep, SessionError> {
    body.prove()?;
    let brep = body.brep();
    for &face in open {
        if brep.face(face).is_none() {
            return Err(SessionError::Invalid("open face is not on the body".to_owned()));
        }
    }
    let done = session
        .with_cx(|cx| {
            scx_offset::shell(
                brep.inner(),
                open,
                Length::from_mm(signed_thickness),
                Join::Extend,
                cx,
            )
        })
        .map_err(|error| map_scx_error(OpKind::Shell, error.kind(), &error))?;
    Ok(brep.carry_changes(done.body, &done.changes, &[]))
}

/// Offset a solid's faces by `distance` along their outward normals.
pub(crate) fn offset_faces_body(
    session: &mut ScxSession,
    body: &SolidBody,
    faces: &[FaceId],
    distance: f64,
) -> Result<Brep, SessionError> {
    body.prove()?;
    let brep = body.brep();
    let len = Length::from_mm(distance);
    let mut asks = Vec::with_capacity(faces.len());
    for &face in faces {
        if brep.face(face).is_none() {
            return Err(SessionError::Invalid("offset face is not on the body".to_owned()));
        }
        asks.push((face, len));
    }
    let done = session
        .with_cx(|cx| scx_offset::offset_faces(brep.inner(), &asks, Join::Extend, cx))
        .map_err(|error| map_scx_error(OpKind::Offset, error.kind(), &error))?;
    Ok(brep.carry_changes(done.body, &done.changes, &[]))
}

/// Extrude one exact planar region on `frame` from `start` to `end` (mm).
pub(crate) fn extrude_planar_region(
    session: &mut ScxSession,
    frame: &Frame,
    region: &Region,
    start: f64,
    end: f64,
) -> Result<SolidBody, SessionError> {
    let span = scx_make::Span::new(Length::from_mm(start), Length::from_mm(end));
    let made = session
        .with_cx(|cx| scx_make::extrude(region, frame, span, cx))
        .map_err(|error| map_scx_error(OpKind::Extrude, error.kind(), &error))?;
    Ok(SolidBody::from_result(Brep::new(made.body), validation() == Validation::EachStep))
}

/// Loft closed planar sections placed on their own frames using `scx_make::loft::loft`.
pub(crate) fn loft_on_planes(
    session: &mut ScxSession,
    sections: &[(Vec<Segment>, Frame)],
) -> Result<Brep, String> {
    let loft_sections: Vec<Section> =
        sections.iter().map(|(segments, frame)| Section::new(*frame, segments.clone())).collect();
    let made = session
        .with_cx(|cx| loft(&loft_sections, &Loft::new(), cx))
        .map_err(|error| format!("loft: {error}"))?;
    Ok(Brep::new(made.body))
}

/// Convert a 2D `Seg2` on the XY plane into one or more 3D [`scx_make::PatchSide`]
/// curves suitable for [`scx_make::loft::sweep_stations`]. Full circles are
/// split into two semicircles so the skinned loop has well-defined seam joints.
fn seg2_to_patch_sides(
    seg: scx_profile::Seg2,
    out: &mut Vec<scx_make::PatchSide>,
) -> Result<(), String> {
    use nodecraft_solidcore::scx_curve::{Circle, Curve, Line};
    use nodecraft_solidcore::scx_num::extent1d::Extent1d;
    use nodecraft_solidcore::scx_num::frame::Sense;
    use nodecraft_solidcore::scx_num::units::Length;
    use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
    use nodecraft_solidcore::scx_nurbs::{KnotVector, NurbsCurve};
    use scx_profile::Seg2;

    match seg {
        Seg2::Line { a, b } => {
            let dir = Vec3::new(b.x - a.x, b.y - a.y, 0.0);
            if dir.length() <= 1.0e-9 {
                return Ok(());
            }
            let line = Line::new(Point3::new(a.x, a.y, 0.0), dir)
                .map_err(|e| format!("sweep line: {e}"))?;
            let interval = Extent1d::new(0.0, 1.0).ok_or_else(|| "line interval".to_owned())?;
            out.push(scx_make::PatchSide::new(Curve::Line(line), interval));
        }
        Seg2::Arc { centre, radius, start, sweep } => {
            if radius <= 1.0e-9 || sweep.abs() <= 1.0e-9 {
                return Ok(());
            }
            let sense = if sweep >= 0.0 { Sense::Forward } else { Sense::Reversed };
            let span = sweep.abs();
            if span >= std::f64::consts::TAU - 1.0e-5 {
                let half = span * 0.5;
                for k in 0..2 {
                    let a0 = start + (k as f64) * if sweep >= 0.0 { half } else { -half };
                    let frame = Frame::new(
                        Point3::new(centre.x, centre.y, 0.0),
                        Vec3::new(0.0, 0.0, 1.0),
                        Vec3::new(a0.cos(), a0.sin(), 0.0),
                    )
                    .ok_or_else(|| "sweep circle frame".to_owned())?;
                    let circle = Circle::new(frame, Length::from_mm(radius), sense)
                        .map_err(|e| format!("sweep circle: {e}"))?;
                    let interval = Extent1d::new(0.0, half)
                        .ok_or_else(|| "circle half interval".to_owned())?;
                    out.push(scx_make::PatchSide::new(Curve::Circle(circle), interval));
                }
            } else {
                let frame = Frame::new(
                    Point3::new(centre.x, centre.y, 0.0),
                    Vec3::new(0.0, 0.0, 1.0),
                    Vec3::new(start.cos(), start.sin(), 0.0),
                )
                .ok_or_else(|| "sweep arc frame".to_owned())?;
                let circle = Circle::new(frame, Length::from_mm(radius), sense)
                    .map_err(|e| format!("sweep arc: {e}"))?;
                let interval = Extent1d::new(0.0, span).ok_or_else(|| "arc interval".to_owned())?;
                out.push(scx_make::PatchSide::new(Curve::Circle(circle), interval));
            }
        }
        Seg2::Cubic { p0, p1, p2, p3 } => {
            let controls =
                vec![[p0.x, p0.y, 0.0], [p1.x, p1.y, 0.0], [p2.x, p2.y, 0.0], [p3.x, p3.y, 0.0]];
            let knots = KnotVector::new(3, vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
                .map_err(|e| format!("sweep cubic knots: {e}"))?;
            let curve =
                NurbsCurve::new(knots, controls, None).map_err(|e| format!("sweep cubic: {e}"))?;
            let interval = Extent1d::new(0.0, 1.0).ok_or_else(|| "cubic interval".to_owned())?;
            out.push(scx_make::PatchSide::new(Curve::Nurbs(std::sync::Arc::new(curve)), interval));
        }
        Seg2::Bezier(bez) => {
            let controls: Vec<[f64; 3]> = bez.controls().iter().map(|p| [p.x, p.y, 0.0]).collect();
            let degree = controls.len().saturating_sub(1);
            if degree == 0 {
                return Ok(());
            }
            let mut knot_vals = vec![0.0; degree + 1];
            knot_vals.extend(std::iter::repeat_n(1.0, degree + 1));
            let knots = KnotVector::new(degree, knot_vals)
                .map_err(|e| format!("sweep bezier knots: {e}"))?;
            let curve =
                NurbsCurve::new(knots, controls, None).map_err(|e| format!("sweep bezier: {e}"))?;
            let interval = Extent1d::new(0.0, 1.0).ok_or_else(|| "bezier interval".to_owned())?;
            out.push(scx_make::PatchSide::new(Curve::Nurbs(std::sync::Arc::new(curve)), interval));
        }
        Seg2::Conic { a, apex, b, w } => {
            let controls = vec![[a.x, a.y, 0.0], [apex.x, apex.y, 0.0], [b.x, b.y, 0.0]];
            let knots = KnotVector::new(2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
                .map_err(|e| format!("sweep conic knots: {e}"))?;
            let weights = vec![1.0, w, 1.0];
            let curve = NurbsCurve::new(knots, controls, Some(weights))
                .map_err(|e| format!("sweep conic: {e}"))?;
            let interval = Extent1d::new(0.0, 1.0).ok_or_else(|| "conic interval".to_owned())?;
            out.push(scx_make::PatchSide::new(Curve::Nurbs(std::sync::Arc::new(curve)), interval));
        }
    }
    Ok(())
}

/// Sweep one 2D profile loop (`Seg2`s on XY) smoothly through placed `Affine`
/// stations using `scx_make::loft::sweep_stations`, producing a single degree-3
/// NURBS surface per profile edge with zero intermediate station edge rings.
pub(crate) fn sweep_profile_stations(
    session: &mut ScxSession,
    profile_segs: &[scx_profile::Seg2],
    stations: &[nodecraft_solidcore::scx_num::math::Affine],
) -> Result<Brep, String> {
    let mut sides = Vec::with_capacity(profile_segs.len());
    for &seg in profile_segs {
        seg2_to_patch_sides(seg, &mut sides)?;
    }
    if sides.is_empty() {
        return Err("Sweep profile has no curves.".to_owned());
    }
    let made = session
        .with_cx(|cx| sweep_stations(&sides, stations, StationEnds::Capped, cx))
        .map_err(|error| format!("sweep_stations: {error}"))?;
    Ok(Brep::new(made.body))
}
