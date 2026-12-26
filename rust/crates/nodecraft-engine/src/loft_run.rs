//! The one loft route behind the Loft node: sections in order, then rails, a point end
//! and end shapes, each run through the kernel's loft function for its case.
//!
//! A flat closed section goes to the solid or surface loft as its exact profile. An open
//! section, or a closed one that is not flat, makes a surface through its sides. A point is
//! the first or the last section and makes a solid to that apex. A surface that the kernel
//! builds as a solid (a point, or rails on closed sections) has its caps taken off.
//!
//! Errors are the bare reason; the node adds its name ("Loft: ").

use nodecraft_solidcore::Brep;
use nodecraft_solidcore::scx_brep::FaceId;
use nodecraft_solidcore::scx_brep::op::Cx;
use nodecraft_solidcore::scx_make::loft::{
    Leave, Loft as LoftHow, LoftEnd, LoftFaces, OpenSection, Section as KernelSection, SpaceEnds,
    SpaceSection, loft, loft_capped, loft_open_space, loft_rails, loft_rails_space,
    loft_rails_to_point, loft_sheet, loft_sheet_with_ends, loft_to_point, loft_to_point_tangent,
    loft_uncapped, matched_sections, open_space_curves,
};
use nodecraft_solidcore::scx_make::{Made, PatchSide, RailFit};
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::units::Resolution;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::scx_nurbs::NurbsCurve;
use nodecraft_solidcore::scx_planar::Region;

use crate::exact_curves::{CurveChain, CurveSpan, placed_spans, touching};

/// One section of a loft, in the order it is wired.
pub(crate) enum Section {
    /// A point: the apex of a cone-like end. Allowed only as the first or the last section.
    Point(Point3),
    /// A curve chain of any kind.
    Curve(CurveChain),
    /// A drawn flat profile. The solid loft takes the record (segments and frame) as it always
    /// has, so existing files keep their result. The chain is needed only on the sheet route,
    /// so a loose extra curve on the sketch does not stop a profile that lofts without it.
    Drawn {
        chain: Result<CurveChain, String>,
        record: (Vec<nodecraft_solidcore::scx_planar::Segment>, Frame),
    },
}

/// How a loft leaves one end section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum End {
    Free,
    /// Straight out of the section (G1).
    Tangent,
    /// Straight out of the section and smoother (G2).
    Curvature,
}

/// The weight of a square end: 1 is the plain square end.
const SQUARE_WEIGHT: f64 = 1.0;

/// What a solid loft of three or more sections, or with rails, says when it folds back on itself.
const FOLDED: &str = "the sections fold back on themselves; check the order they are wired in";

/// A loft to run: its sections, rails and settings.
pub(crate) struct LoftRun {
    pub sections: Vec<Section>,
    pub rails: Vec<CurveChain>,
    pub ruled: bool,
    pub ends: [End; 2],
    pub solid: bool,
}

/// The finished loft and the warnings for settings it did not use.
pub(crate) struct LoftOutput {
    pub brep: Brep,
    pub warnings: Vec<String>,
}

/// The kernel's end shape for one end of a loft.
fn kernel_end(end: End) -> LoftEnd {
    match end {
        End::Free => LoftEnd::Free,
        End::Tangent => LoftEnd::Square { weight: SQUARE_WEIGHT, order: 1 },
        End::Curvature => LoftEnd::Square { weight: SQUARE_WEIGHT, order: 2 },
    }
}

/// The frame of a plane placed by `matrix`: its origin, its x axis and its normal.
fn frame_of(matrix: &nodecraft_exact::Affine3) -> Option<Frame> {
    let column = |index: usize| {
        let c = matrix.linear_column(index);
        Vec3::new(c[0], c[1], c[2])
    };
    let t = matrix.translation();
    Frame::new(Point3::new(t[0], t[1], t[2]), column(2), column(0))
}

/// The flat closed section as a kernel section, or `None` when the section is open or not flat.
fn flat_section(section: &Section) -> Result<Option<KernelSection>, String> {
    match section {
        Section::Point(_) => Ok(None),
        Section::Drawn { record: (segments, frame), .. } => {
            Ok(Some(KernelSection::new(*frame, segments.clone())))
        }
        Section::Curve(chain) => {
            let Some((matrix, outline)) = chain.outline() else { return Ok(None) };
            let frame = frame_of(&matrix).ok_or("section plane is degenerate")?;
            let segments = outline
                .segs
                .iter()
                .copied()
                .map(crate::record_seg2_to_scx)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Some(KernelSection::new(frame, segments)))
        }
    }
}

/// The flat section with its outline read as every profile is, so an outline that crosses or
/// touches itself is an error here and not a body whose walls cannot be drawn.
fn read_outline(section: KernelSection) -> Result<KernelSection, String> {
    let resolution = nodecraft_kernel_profile::document().resolution();
    let region = Region::new_collapsing(section.segments, Vec::new(), resolution)
        .map_err(|error| format!("a section's outline is not one clean shape: {error}"))?;
    Ok(KernelSection::new(section.frame, region.outer().segments().to_vec()))
}

/// The chain of a section that is not a point.
fn chain_of(section: &Section) -> Result<&CurveChain, String> {
    match section {
        Section::Point(_) => Err("a point is not a curve".into()),
        Section::Curve(chain) => Ok(chain),
        Section::Drawn { chain, .. } => chain.as_ref().map_err(Clone::clone),
    }
}

/// The chain of a section, mutably, when it has one.
fn chain_mut(section: &mut Section) -> Option<&mut CurveChain> {
    match section {
        Section::Point(_) => None,
        Section::Curve(chain) => Some(chain),
        Section::Drawn { chain, .. } => chain.as_mut().ok(),
    }
}

/// Turns each open section to run the way of the section before it, so the sheet between them
/// does not twist. The two ends are compared as pairs: start to start and end to end against
/// start to end and end to start.
fn orient_open_sections(sections: &mut [Section]) {
    let mut previous: Option<(Point3, Point3)> = None;
    for section in sections.iter_mut() {
        let Some(chain) = chain_mut(section) else {
            previous = None;
            continue;
        };
        if let (Some((p0, p1)), Some(a), Some(b)) = (previous, chain.start(), chain.end()) {
            if !chain.closed && p0.distance(a) + p1.distance(b) > p0.distance(b) + p1.distance(a) {
                *chain = chain.reversed();
            }
        }
        previous = chain.start().zip(chain.end());
    }
}

/// A section's curves as the sides of the kernel's sheet and capped lofts.
///
/// A closed section that is one curve goes in as its two halves. The kernel starts such a
/// section at its point nearest the section before, which twists sections set to one side of
/// each other; a section with a joint it keeps as given.
fn section_sides(spans: &[CurveSpan]) -> Result<Vec<PatchSide>, String> {
    match spans {
        [whole] if whole.start().distance(whole.end()) <= touching() => {
            let halves = whole.halves().ok_or("a closed section curve has no length")?;
            Ok(halves.iter().map(CurveSpan::side).collect())
        }
        _ => Ok(spans.iter().map(CurveSpan::side).collect()),
    }
}

/// A kernel result as the body it made, or the kernel's reason.
fn made<T>(result: Result<Made<T>, impl std::fmt::Display>) -> Result<Made<T>, String> {
    result.map_err(|error| error.to_string())
}

/// One rail as a single NURBS curve, joined from its pieces.
fn rail_curve(rail: &CurveChain, resolution: Resolution) -> Result<NurbsCurve<3>, String> {
    let pieces = rail.spans.iter().map(|span| span.to_nurbs()).collect::<Result<Vec<_>, _>>()?;
    nodecraft_solidcore::scx_make::loft::joined_pieces(&pieces, resolution.zone().mm())
        .map_err(|error| format!("rail: {error}"))
}

/// A solid of three or more sections, or with rails, must have a positive volume: a loft whose
/// sections fold back on themselves comes out inside out, and that is an error, not a body.
fn checked_solid(brep: Brep) -> Result<Brep, String> {
    match nodecraft_layers::kernel_volume(&brep) {
        Ok(volume) if volume > 0.0 => Ok(brep),
        Ok(volume) => Err(format!("{FOLDED} (volume {volume:.3})")),
        Err(reason) => Err(format!("{FOLDED}: {reason}")),
    }
}

/// The made solid with its cap faces taken off: the surface of its walls.
fn without_caps(made: Made<LoftFaces>, cx: &mut Cx<'_>) -> Result<Brep, String> {
    let caps: Vec<FaceId> = [made.faces.start, made.faces.end].into_iter().flatten().collect();
    if caps.is_empty() {
        return Ok(Brep::new(made.body));
    }
    let removal = scx_local::remove_faces(&made.body, &caps, cx)
        .map_err(|error| format!("cap removal: {error}"))?;
    Ok(Brep::new(removal.done.body))
}

impl LoftRun {
    /// Run the loft on the kernel: its route is chosen by the sections, the rails and the point.
    pub(crate) fn run(self, kernel: &mut crate::kernel_pool::Kernel) -> Result<LoftOutput, String> {
        let LoftRun { mut sections, rails, ruled, ends, solid } = self;
        let mut warnings = Vec::new();
        let resolution = nodecraft_kernel_profile::document().resolution();

        let points: Vec<usize> = sections
            .iter()
            .enumerate()
            .filter(|(_, section)| matches!(section, Section::Point(_)))
            .map(|(index, _)| index)
            .collect();
        if points.len() > 1 {
            return Err("only one end can be a point".into());
        }
        let at_start = points.first() == Some(&0);
        if let Some(&index) = points.first() {
            if index != 0 && index + 1 != sections.len() {
                return Err("a point can only be the first or the last section".into());
            }
        }
        let apex = match sections.get(points.first().copied().unwrap_or(usize::MAX)) {
            Some(Section::Point(p)) => Some(*p),
            _ => None,
        };
        sections.retain(|section| !matches!(section, Section::Point(_)));
        if sections.is_empty() {
            return Err("a point needs a section to loft to".into());
        }
        if apex.is_none() && sections.len() < 2 {
            return Err("at least two sections are needed".into());
        }

        // With a point at the start the loft runs the other way round: the section that stays
        // at the end is then the one whose end shape is kept.
        let (end_shape, apex_shape) =
            if at_start { (ends[1], ends[0]) } else { (ends[0], ends[1]) };
        if apex.is_some() && ruled {
            warnings.push("Ruled has no effect on a loft to a point.".into());
        }
        if at_start {
            sections.reverse();
        }
        orient_open_sections(&mut sections);
        let rails: Vec<CurveChain> =
            if at_start { rails.iter().map(CurveChain::reversed).collect() } else { rails };
        let rail_curves =
            rails.iter().map(|rail| rail_curve(rail, resolution)).collect::<Result<Vec<_>, _>>()?;
        if !rail_curves.is_empty() && ruled {
            warnings.push("Ruled has no effect on a loft with rails.".into());
        }

        let flats: Vec<Option<KernelSection>> =
            sections.iter().map(flat_section).collect::<Result<_, _>>()?;
        let flat: Option<Vec<KernelSection>> = flats.into_iter().collect();
        let flat = flat
            .map(|flat| flat.into_iter().map(read_outline).collect::<Result<Vec<_>, _>>())
            .transpose()?;
        let accuracy = resolution.zone_accuracy();
        let fit = RailFit::Scale;

        if let Some(apex) = apex {
            let flat = flat.ok_or("a point needs closed flat sections")?;
            let dome = apex_shape != End::Free;
            if dome {
                if flat.len() != 1 {
                    return Err("a point with an end shape needs one closed flat section".into());
                }
                if !rail_curves.is_empty() {
                    return Err("a point with an end shape cannot take rails".into());
                }
                if end_shape != End::Free {
                    warnings.push(
                        "The end shape of the section is not used by a dome to a point.".into(),
                    );
                }
            }
            let many = flat.len() >= 3 || !rail_curves.is_empty();
            let start = kernel_end(end_shape);
            let made_point = kernel.with_cx(|cx| {
                if dome {
                    made(loft_to_point_tangent(&flat[0], apex, cx))
                } else if rail_curves.is_empty() {
                    made(loft_to_point(&flat, apex, start, cx))
                } else if start == LoftEnd::Free {
                    made(loft_rails_to_point(&flat, apex, &rail_curves, fit, accuracy, cx))
                } else {
                    Err("rails to a point need free ends".into())
                }
            })?;
            let brep = if solid {
                if many {
                    checked_solid(Brep::new(made_point.body))?
                } else {
                    Brep::new(made_point.body)
                }
            } else {
                kernel.with_cx(|cx| without_caps(made_point, cx))?
            };
            return Ok(LoftOutput { brep, warnings });
        }

        if let Some(flat) = flat {
            let how = LoftHow::new().with_ends(kernel_end(ends[0]), kernel_end(ends[1]));
            let many = flat.len() >= 3 || !rail_curves.is_empty();
            if !rail_curves.is_empty() {
                let made_rails = kernel
                    .with_cx(|cx| made(loft_rails(&flat, &how, &rail_curves, fit, accuracy, cx)))?;
                let brep = if solid {
                    checked_solid(Brep::new(made_rails.body))?
                } else {
                    kernel.with_cx(|cx| without_caps(made_rails, cx))?
                };
                return Ok(LoftOutput { brep, warnings });
            }
            if ruled && ends != [End::Free; 2] {
                return Err("a ruled loft has straight walls, so it needs free ends".into());
            }
            // Between two sections the plain loft is straight already.
            let brep = if ruled && flat.len() > 2 {
                // Degree 1 across the sections is straight between each pair of them. The
                // match gives every section the same count of curves, as the smooth loft has.
                kernel.with_cx(|cx| -> Result<Brep, String> {
                    let matched = matched_sections(&flat, &LoftHow::new(), &[], cx)
                        .map_err(|error| error.to_string())?;
                    let sides = matched
                        .iter()
                        .map(|section| {
                            section_sides(&placed_spans(&section.frame, &section.segments)?)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    if solid {
                        made(loft_capped(&sides, 1, cx)).map(|m| Brep::new(m.body))
                    } else {
                        made(loft_sheet(&sides, 1, [Leave::default(); 2], cx))
                            .map(|m| Brep::new(m.body))
                    }
                })?
            } else if solid {
                kernel.with_cx(|cx| made(loft(&flat, &how, cx)).map(|m| Brep::new(m.body)))?
            } else {
                kernel
                    .with_cx(|cx| made(loft_uncapped(&flat, &how, cx)).map(|m| Brep::new(m.body)))?
            };
            let brep = if solid && many { checked_solid(brep)? } else { brep };
            return Ok(LoftOutput { brep, warnings });
        }

        // The sheet route: the sides of each section, with the same number of curves in each.
        let chains: Vec<&CurveChain> = sections.iter().map(chain_of).collect::<Result<_, _>>()?;
        let closed: Vec<bool> = chains.iter().map(|c| c.closed).collect();
        if let (Some(open), Some(shut)) =
            (closed.iter().position(|c| !c), closed.iter().position(|c| *c))
        {
            return Err(format!(
                "section {} is open but section {} is closed; a loft needs all its sections open or all closed",
                open + 1,
                shut + 1
            ));
        }
        let all_open = closed.iter().all(|c| !c);
        if all_open && solid {
            warnings.push("Open sections make a surface, so Result solid is not used.".into());
        }
        let sides: Vec<Vec<PatchSide>> =
            chains.iter().map(|c| section_sides(&c.spans)).collect::<Result<_, _>>()?;
        let degree = if ruled { 1 } else { 2 };
        let sheet_ends = [kernel_end(ends[0]), kernel_end(ends[1])];
        let free = sheet_ends.iter().all(|e| *e == LoftEnd::Free);
        let same_count = sides.iter().all(|s| s.len() == sides[0].len());
        let solid_closed = solid && !all_open;
        let many = sections.len() >= 3 || !rail_curves.is_empty();
        let brep = kernel.with_cx(|cx| -> Result<Brep, String> {
            if !rail_curves.is_empty() {
                if !free {
                    return Err("rails on open sections need free ends".into());
                }
                let spaces: Vec<OpenSection> = sides
                    .iter()
                    .map(|s| OpenSection::Space(SpaceSection::new(s.clone())))
                    .collect();
                let ends = if solid_closed { SpaceEnds::Capped } else { SpaceEnds::Open };
                let curves = open_space_curves(&spaces, cx).map_err(|error| error.to_string())?;
                return made(loft_rails_space(&curves, &rail_curves, fit, accuracy, ends, cx))
                    .map(|m| Brep::new(m.body));
            }
            if solid_closed {
                if !free {
                    return Err("a solid of sections that are not flat needs free ends".into());
                }
                made(loft_capped(&sides, degree, cx)).map(|m| Brep::new(m.body))
            } else if same_count {
                if free {
                    made(loft_sheet(&sides, degree, [Leave::default(); 2], cx))
                        .map(|m| Brep::new(m.body))
                } else {
                    made(loft_sheet_with_ends(&sides, sheet_ends, cx)).map(|m| Brep::new(m.body))
                }
            } else if free {
                let spaces: Vec<OpenSection> = sides
                    .iter()
                    .map(|s| OpenSection::Space(SpaceSection::new(s.clone())))
                    .collect();
                made(loft_open_space(&spaces, cx)).map(|m| Brep::new(m.body))
            } else {
                Err("end shapes on a surface need sections with the same number of curves".into())
            }
        })?;
        let brep = if solid_closed && many { checked_solid(brep)? } else { brep };
        Ok(LoftOutput { brep, warnings })
    }
}
