//! What the nodes that add a feature to a part share: joining the feature's solids on, and the
//! colour of the faces it brings.

use nodecraft_solidcore::SolidBody;
use scx_boolean::BooleanOp;

/// `made`, a feature's result on the bodies of `part`, with its new faces in the part's colour
/// (`Brep::with_part_colour`).
pub(super) fn in_part_colour(made: &SolidBody, part: &[SolidBody]) -> Result<SolidBody, String> {
    let bodies: Vec<_> = part.iter().map(SolidBody::brep).collect();
    let painted =
        nodecraft_solidcore::with_cx(|cx| made.brep().clone().with_part_colour(&bodies, cx))
            .map_err(|error| format!("Colour of the new faces: {error}"))?;
    let painted = SolidBody::new(painted);
    painted.carry_proof_from(made);
    Ok(painted)
}

/// Whether `made`, a feature's result on the bodies of `part`, is that part still.
pub(super) fn untouched(made: &[SolidBody], part: &[SolidBody]) -> bool {
    made.len() == part.len() && made.iter().zip(part).all(|(made, part)| made.is_same(part))
}

/// Join a feature's solids to the bodies of a part, in the part's colour.
pub(super) fn join_to_part(
    part: Vec<SolidBody>,
    additions: Vec<SolidBody>,
) -> Result<Vec<SolidBody>, String> {
    let joined = union_or_combine(part.clone(), additions);
    joined.iter().map(|body| in_part_colour(body, &part)).collect()
}

/// Whether the boxes round two bodies come within `tol` of each other.
pub(super) fn aabb_touches(a: &SolidBody, b: &SolidBody, tol: f64) -> bool {
    let (Some((alo, ahi)), Some((blo, bhi))) = (a.brep().bounds(), b.brep().bounds()) else {
        return true;
    };
    alo[0] - tol <= bhi[0]
        && blo[0] - tol <= ahi[0]
        && alo[1] - tol <= bhi[1]
        && blo[1] - tol <= ahi[1]
        && alo[2] - tol <= bhi[2]
        && blo[2] - tol <= ahi[2]
}

/// Union each addition with the first target it touches, or leave it as a body of its own.
pub(super) fn union_or_combine(
    mut targets: Vec<SolidBody>,
    additions: Vec<SolidBody>,
) -> Vec<SolidBody> {
    for add in additions {
        let mut merged = false;
        for target in &mut targets {
            if !aabb_touches(target, &add, 1.0e-3) {
                continue;
            }
            let result = nodecraft_solidcore::with_cx(|cx| {
                scx_boolean::boolean(
                    target.brep().inner(),
                    add.brep().inner(),
                    BooleanOp::Union,
                    cx,
                )
            });
            if let Ok(done) = result
                && done.body.faces().len() > 0
            {
                let carried = target.brep().carry_changes(done.body, &done.changes, &[add.brep()]);
                *target = SolidBody::new(carried);
                merged = true;
                break;
            }
        }
        if !merged {
            targets.push(add);
        }
    }
    targets
}
