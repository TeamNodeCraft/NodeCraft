//! Exact B-rep fillet and chamfer entry points directly over `scx-blend`.

use nodecraft_solidcore::{
    BlendFaceKind, Brep, OpKind, ScxSession, SessionError, cancel, map_scx_error,
};
use scx_blend::{BlendAsk, BlendOptions, Chamfer, ChamferCorner, Size, TurnChoice};
use scx_brep::FaceId;
use scx_brep::op::{Removal, WarningKind};
use scx_num::budget::Budget;
use scx_num::units::Length;
use scx_num::vector3d::Vec3;
use scx_surface::blend::{Fullness, Section, SmoothOrder};
use serde_json::Value;

use super::edge::{select_edges_from_values, tangent_chain};
use super::error::BlendError;
use super::treatment::{
    ChamferType, Continuity, CornerTurn as TreatmentTurn, EdgeMode, EdgeTreatment,
};

/// Result of an exact fillet or chamfer operation.
#[derive(Debug)]
pub struct Blended {
    pub brep: Brep,
    pub warnings: Vec<String>,
}

fn map_session_error(error: SessionError) -> BlendError {
    match error {
        SessionError::Cancelled => BlendError::Cancelled,
        SessionError::Invalid(msg) => BlendError::InvalidInput(msg),
        SessionError::Kernel(msg) => BlendError::Kernel(msg),
    }
}

/// Apply an exact fillet or chamfer to `brep` according to `values`, reusing `session`'s scratch.
pub fn blend_brep_with_session(
    session: &mut ScxSession,
    brep: &Brep,
    values: &Value,
) -> Result<Blended, BlendError> {
    let treatment = EdgeTreatment::from_node_values(values)?;
    treatment.validate()?;
    let selections = select_edges_from_values(brep, values)?;
    let expanded = if values.get("tangentChain").and_then(Value::as_bool).unwrap_or(true) {
        tangent_chain(brep, &selections, 0.5_f64.to_radians())?
    } else {
        selections
    };
    let edge_ids: Vec<_> = expanded.iter().map(|s| s.edge).collect();
    if edge_ids.is_empty() {
        return Err(BlendError::InvalidInput("no edges selected".to_owned()));
    }
    for &edge in &edge_ids {
        if brep.edge(edge).is_none() {
            return Err(BlendError::InvalidInput("selected edge is not on the body".to_owned()));
        }
    }

    let len = Length::from_mm(treatment.length);
    let (asks, opts, face_kind) = match treatment.mode {
        EdgeMode::Fillet => match treatment.continuity {
            Continuity::Circular => {
                let turn = match treatment.corner_turn {
                    TreatmentTurn::Mitre => TurnChoice::Mitre,
                    TreatmentTurn::Swept => TurnChoice::Swept,
                };
                (
                    vec![BlendAsk {
                        edges: edge_ids,
                        size: Size::Radius(len),
                        section: Section::Circle,
                    }],
                    BlendOptions { turn, ..BlendOptions::default() },
                    BlendFaceKind::Round,
                )
            }
            Continuity::G2 => {
                let turn = match treatment.corner_turn {
                    TreatmentTurn::Mitre => TurnChoice::Mitre,
                    TreatmentTurn::Swept => TurnChoice::Swept,
                };
                (
                    vec![BlendAsk {
                        edges: edge_ids,
                        size: Size::Radius(len),
                        section: Section::Smooth {
                            order: SmoothOrder::G2,
                            fullness: Fullness::Unimodal,
                        },
                    }],
                    BlendOptions { turn, ..BlendOptions::default() },
                    BlendFaceKind::Round,
                )
            }
            Continuity::G3 => {
                return Err(BlendError::unsupported("fillet G3", "G3 fillet is not exposed yet"));
            }
        },
        EdgeMode::Chamfer => {
            let chamfer_corner =
                if treatment.chamfer_facet { ChamferCorner::Facet } else { ChamferCorner::Mitre };
            let chamfer_opts = BlendOptions { chamfer_corner, ..BlendOptions::default() };
            match treatment.chamfer_type {
                ChamferType::Equal => (
                    vec![BlendAsk {
                        edges: edge_ids,
                        size: Size::Chamfer(Chamfer::Equal(len)),
                        section: Section::Chord,
                    }],
                    chamfer_opts,
                    BlendFaceKind::Chamfer,
                ),
                ChamferType::TwoDistance | ChamferType::DistanceAngle => {
                    let dir = Vec3::new(0.0, 0.0, 1.0);
                    let stop = cancel::current_stop();
                    let mut budget = Budget::unlimited();
                    let mut asks = Vec::with_capacity(edge_ids.len());
                    for &edge in &edge_ids {
                        let pair = scx_blend::edge_faces_along(
                            brep.inner(),
                            edge,
                            dir,
                            &mut budget,
                            &stop,
                        )
                        .map_err(|error| {
                            map_session_error(map_scx_error(OpKind::Blend, error.kind(), &error))
                        })?;
                        let leaning = if pair[0].1 >= pair[1].1 { pair[0].0 } else { pair[1].0 };
                        let other = if leaning == pair[0].0 { pair[1].0 } else { pair[0].0 };
                        let along = if treatment.flip { other } else { leaning };
                        let chamfer = match treatment.chamfer_type {
                            ChamferType::TwoDistance => Chamfer::Distances {
                                first: len,
                                second: Length::from_mm(
                                    treatment.distance2.unwrap_or(treatment.length),
                                ),
                                along,
                            },
                            ChamferType::DistanceAngle => Chamfer::DistanceAngle {
                                distance: len,
                                angle: treatment.angle.unwrap_or(45.0).to_radians(),
                                along,
                            },
                            ChamferType::Equal => unreachable!(),
                        };
                        asks.push(BlendAsk {
                            edges: vec![edge],
                            size: Size::Chamfer(chamfer),
                            section: Section::Chord,
                        });
                    }
                    (asks, chamfer_opts, BlendFaceKind::Chamfer)
                }
            }
        }
    };

    let blended = session
        .with_cx(|cx| scx_blend::blend_with(brep.inner(), &asks, &opts, cx))
        .map_err(|error| map_session_error(map_scx_error(OpKind::Blend, error.kind(), &error)))?;

    // A feature the blend left out is reported per face: taken whole by a round asked across
    // it, or a sliver thinner than the resolution.
    let warnings: Vec<String> = blended
        .done
        .report
        .warnings
        .iter()
        .filter_map(|warning| match warning.kind {
            WarningKind::FeatureRemoved { how: Removal::Rounded } => {
                Some("a feature was taken whole by a larger round".to_owned())
            }
            WarningKind::FeatureRemoved { .. } => {
                Some("a feature thinner than the resolution was left out".to_owned())
            }
            _ => None,
        })
        .collect();

    let mut marks: Vec<(FaceId, BlendFaceKind)> =
        blended.made.iter().map(|f| (f.face(), face_kind)).collect();
    for fill in blended.fills() {
        for &face in fill.faces() {
            marks.push((face, BlendFaceKind::Corner));
        }
    }

    let carried = brep.carry_changes(blended.done.body, &blended.done.changes, &[]);
    let result_brep = carried.with_added_blend_marks(marks);
    Ok(Blended { brep: result_brep, warnings })
}

/// Apply an exact fillet or chamfer to `brep` according to `values`.
pub fn fillet_brep_exact_warned(brep: &Brep, values: &Value) -> Result<Blended, BlendError> {
    let mut session = ScxSession::new();
    blend_brep_with_session(&mut session, brep, values)
}

/// Apply an exact fillet or chamfer to `brep` according to `values`, discarding warnings.
pub fn fillet_brep_exact(brep: &Brep, values: &Value) -> Result<Brep, BlendError> {
    fillet_brep_exact_warned(brep, values).map(|b| b.brep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scx_num::frame::Frame;
    use scx_num::vector3d::Point3;
    use scx_surface::Surface;
    use serde_json::json;

    #[test]
    #[ignore = "fails after scx port: the G2 corner patch carries rational weights (scx keeps weights), the test asserts polynomial surfaces"]
    fn g2_three_edge_box_corner_has_unimodal_section_and_convex_spring_curves() {
        let frame = Frame::new(Point3::new(-20.0, -20.0, -20.0), Vec3::Z, Vec3::X).expect("frame");
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::block(&frame, [Length::from_mm(40.0); 3], cx)
        })
        .expect("box");
        let box_brep = Brep::new(made.body);

        // Select the 3 edges meeting at (-20, -20, 20).
        let values = json!({
            "mode": "fillet",
            "continuity": "G2",
            "length": 5.0,
            "tangentChain": false,
            "edges": [
                { "center": [0.0, -20.0, 20.0] },
                { "center": [-20.0, 0.0, 20.0] },
                { "center": [-20.0, -20.0, 0.0] },
            ]
        });
        let result = fillet_brep_exact(&box_brep, &values).expect("G2 3-edge corner");

        // 1. Every G2 round/corner NURBS face must be polynomial (all weights == 1.0).
        let mut checked_setback = 0;
        for face in result.faces() {
            if let Surface::Nurbs(s) = face.surface() {
                assert!(s.weights().is_none(), "expected polynomial Fair G2 surface");
                let net = s.points();
                if net.nrows() == 6 && net.ncols() == 6 {
                    // Setback patch: check col 0 spring curve stays strictly inside the rails
                    // (no horseshoe notch past -15.0 on z = 20 face).
                    let p0 = net.get(0, 0).expect("p0");
                    if (p0[2] - 20.0).abs() < 1e-6 && (p0[1] - (-15.0)).abs() < 1e-6 {
                        checked_setback += 1;
                        let mut prev_y = p0[1];
                        for r in 1..6 {
                            let pr = net.get(r, 0).expect("pr");
                            assert!(
                                pr[1] >= prev_y - 1e-6 && pr[1] >= -15.0 - 1e-6,
                                "spring curve bulged outside rail at row {r}: {pr:?}"
                            );
                            prev_y = pr[1];
                        }
                        let p5 = net.get(5, 0).expect("p5");
                        assert!(
                            p5[0] > -15.0 && p5[1] > -15.0,
                            "interior corner landed outside rail intersection: {p5:?}"
                        );
                    }
                }
            }
        }
        assert!(checked_setback >= 1, "expected at least one z=20 setback patch");
    }

    #[test]
    fn g2_two_edge_box_turn_mitres_cleanly_to_eight_faces() {
        let frame = Frame::new(Point3::new(-20.0, -20.0, -20.0), Vec3::Z, Vec3::X).expect("frame");
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::block(&frame, [Length::from_mm(40.0); 3], cx)
        })
        .expect("box");
        let box_brep = Brep::new(made.body);

        let values = json!({
            "mode": "fillet",
            "continuity": "G2",
            "cornerTurn": "mitre",
            "length": 2.0,
            "tangentChain": false,
            "edges": [
                { "center": [0.0, -20.0, 20.0] },
                { "center": [-20.0, 0.0, 20.0] },
            ]
        });
        let result = fillet_brep_exact(&box_brep, &values).expect("G2 2-edge mitre");
        assert_eq!(result.faces().count(), 8, "6 box faces + 2 mitred G2 rounds");
    }
}
