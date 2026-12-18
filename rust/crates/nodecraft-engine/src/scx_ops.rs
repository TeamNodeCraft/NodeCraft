//! Direct `scx` operation helpers used by `nodecraft-engine`.

use nodecraft_solidcore::{
    Brep, OpKind, ScxSession, SessionError, SolidBody, Validation, map_scx_error, validation,
};
use scx_boolean::BooleanOp;
use scx_brep::FaceId;
use scx_make::loft::{Loft, Section, loft};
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
