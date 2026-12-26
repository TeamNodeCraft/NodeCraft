//! How far an extrusion runs from its profile: its direction and length, and what it takes from
//! the part it is on. A sketch profile and a picked face are both a region on a frame here.

use nodecraft_solidcore::SolidBody;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_planar::Region;
use scx_boolean::BooleanOp;

use crate::kernel_pool::Kernel;

/// The side of its profile an extrusion is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    Forward,
    Reverse,
    /// The whole length, centred on the profile.
    Both,
}

/// How an extrusion runs, as the node's values say.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Run {
    pub side: Side,
    pub amount: f64,
    /// Go on to the far end of the part, whatever the amount.
    pub through_all: bool,
    /// Start at the part's surface inside the profile's outline, this far above it, and not at
    /// the profile. It has no meaning on both sides of a profile.
    pub from_surface: Option<f64>,
}

impl Run {
    /// Whether the part decides where the extrusion starts or ends.
    pub(crate) fn needs_part(&self) -> bool {
        self.through_all || self.surface().is_some()
    }

    /// How far above the part's surface the extrusion starts, if that is where it starts.
    pub(crate) fn surface(&self) -> Option<f64> {
        self.from_surface.filter(|_| self.side != Side::Both)
    }

    /// The least and greatest height above the profile, by the node's own values. `forward` is
    /// the sign of the way the profile runs when it is not reversed.
    pub(crate) fn span(&self, forward: f64) -> [f64; 2] {
        match self.side {
            Side::Forward => between(0.0, forward * self.amount),
            Side::Reverse => between(0.0, -forward * self.amount),
            Side::Both => between(-0.5 * self.amount, 0.5 * self.amount),
        }
    }

    /// The same on the bodies of `part`, for `op`. `None` when the extrusion is to start at the
    /// part's surface and there is none inside the outline, or when it is a cut through all of
    /// a part that lies the other way.
    pub(crate) fn span_on(
        &self,
        kernel: &mut Kernel,
        (frame, region): (&Frame, &Region),
        forward: f64,
        part: &[SolidBody],
        op: BooleanOp,
    ) -> Result<Option<[f64; 2]>, String> {
        if !self.needs_part() {
            return Ok(Some(self.span(forward)));
        }
        let [low, high] = reach(kernel, part, frame)?
            .ok_or_else(|| "Extrude: the part has no solid to measure.".to_owned())?;
        let depth = high - low;
        let up = (forward > 0.0) == (self.side == Side::Forward);
        // A join adds to the outside of the part; the others work on the material inside it.
        let joins = op == BooleanOp::Union;
        let start = match self.surface() {
            None => 0.0,
            Some(above) => {
                let column = [low - depth, high + depth];
                let Some(inside) = reach_inside(kernel, part, frame, region, column)? else {
                    return Ok(None);
                };
                // A cut starts where its way first meets the part, a join where it leaves it.
                (if up == joins { inside[1] } else { inside[0] }) + above
            }
        };
        if !self.through_all {
            let length = if up { self.amount } else { -self.amount };
            return Ok(Some(between(start, start + length)));
        }
        // A cut goes on past the part, so that it does not end on one of the part's own faces.
        let past = if joins { 0.0 } else { depth };
        let (bottom, top) = (low - past, high + past);
        let (from, to) = match self.side {
            Side::Both => (bottom.min(start), top.max(start)),
            _ if up => (start, top),
            _ => (bottom, start),
        };
        let resolution = nodecraft_kernel_profile::document().resolution().zone().mm();
        if to - from <= resolution {
            if op == BooleanOp::Subtract {
                return Ok(None);
            }
            return Err(
                "Extrude: the part doesn't go on past the profile in that direction.".to_owned()
            );
        }
        Ok(Some([from, to]))
    }
}

fn between(a: f64, b: f64) -> [f64; 2] {
    [a.min(b), a.max(b)]
}

/// The least and greatest height of `bodies` above `frame`'s plane.
fn reach(
    kernel: &mut Kernel,
    bodies: &[SolidBody],
    frame: &Frame,
) -> Result<Option<[f64; 2]>, String> {
    let mut whole: Option<[f64; 2]> = None;
    for body in bodies {
        let [low, high] = kernel
            .with_cx(|cx| body.brep().reach_along(frame, cx))
            .map_err(|error| format!("Extrude: measuring the part: {error}"))?;
        whole = Some(whole.map_or([low, high], |[l, h]| [l.min(low), h.max(high)]));
    }
    Ok(whole)
}

/// [`reach`] of the material inside the outline `region` draws on `frame`, between the heights
/// `column`. A feature elsewhere on the part has no say in it.
fn reach_inside(
    kernel: &mut Kernel,
    part: &[SolidBody],
    frame: &Frame,
    region: &Region,
    column: [f64; 2],
) -> Result<Option<[f64; 2]>, String> {
    let failed = |error| format!("Extrude: finding the part's surface: {error}");
    let column = crate::scx_ops::extrude_planar_region(kernel, frame, region, column[0], column[1])
        .map_err(failed)?;
    let mut inside = Vec::with_capacity(part.len());
    for body in part {
        inside.extend(
            crate::scx_ops::boolean_outcome(kernel, body, &column, BooleanOp::Intersect)
                .map_err(failed)?,
        );
    }
    reach(kernel, &inside, frame)
}
