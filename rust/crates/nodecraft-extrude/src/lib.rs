//! Extrude a planar `scx` face along its outward normal.

#![forbid(unsafe_code)]

use std::fmt;

use nodecraft_solidcore::{Brep, with_cx};
use scx_brep::{EdgeId, EdgeShape, FaceId, FaceSide};
use scx_curve::Curve;
use scx_num::extent1d::Extent1d;
use scx_num::frame::{Frame, Sense};
use scx_num::units::Length;
use scx_num::vector2d::Point2;
use scx_num::vector3d::{Point3, Vec3};
use scx_planar::{Region, Segment};
use scx_surface::Surface;

/// Errors of the face-plane, boundary, and extrusion helpers.
#[derive(Debug)]
pub enum ExtrudeError {
    Kernel { operation: &'static str, message: String },
    NoSurface(FaceId),
    NotPlanar { face: FaceId, deviation: f64 },
    NoBoundaryLoops(FaceId),
    NoCurve { face: FaceId, edge: EdgeId },
    DegenerateLoop { loop_index: usize },
    InvalidDistance(f64),
    EmptyProfile,
}

impl fmt::Display for ExtrudeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Kernel { operation, message } => write!(f, "{operation}: {message}"),
            Self::NoSurface(face) => write!(f, "face {face:?} has no surface"),
            Self::NotPlanar { face, deviation } => {
                write!(f, "face {face:?} is not planar (deviation {deviation})")
            }
            Self::NoBoundaryLoops(face) => write!(f, "face {face:?} has no boundary loops"),
            Self::NoCurve { face, edge } => {
                write!(f, "face {face:?} boundary edge {edge:?} has no 3D curve")
            }
            Self::DegenerateLoop { loop_index } => {
                write!(f, "boundary loop {loop_index} has fewer than three points")
            }
            Self::InvalidDistance(distance) => {
                write!(f, "extrude amount must be greater than zero (got {distance})")
            }
            Self::EmptyProfile => write!(f, "profile has no curves"),
        }
    }
}

impl std::error::Error for ExtrudeError {}

/// A planar face's plane: origin point, outward unit normal, and planarity deviation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FacePlane {
    pub point: Point3,
    pub normal: Vec3,
    pub deviation: f64,
}

impl FacePlane {
    #[must_use]
    pub fn signed_distance(&self, point: Point3) -> f64 {
        self.normal.dot(point - self.point)
    }
}

/// One oriented boundary segment of a face loop.
#[derive(Debug, Clone)]
pub struct LoopSegment {
    pub curve: Curve,
    pub interval: Extent1d,
    pub sense: bool,
    pub edge: EdgeId,
}

impl LoopSegment {
    pub fn start_point(&self) -> Result<Point3, ExtrudeError> {
        let t = if self.sense { self.interval.min() } else { self.interval.max() };
        Ok(self.curve.point(t))
    }

    pub fn end_point(&self) -> Result<Point3, ExtrudeError> {
        let t = if self.sense { self.interval.max() } else { self.interval.min() };
        Ok(self.curve.point(t))
    }
}

/// One closed boundary loop of a face.
#[derive(Debug, Clone)]
pub struct BoundaryLoop {
    pub segments: Vec<LoopSegment>,
}

/// The planar face's loops.
#[derive(Debug, Clone)]
pub struct FaceBoundary {
    pub loops: Vec<BoundaryLoop>,
}

/// Read the plane of a planar face, with its normal oriented outward from the solid.
pub fn face_plane(brep: &Brep, face_id: FaceId) -> Result<FacePlane, ExtrudeError> {
    let face = brep.face(face_id).ok_or(ExtrudeError::NoSurface(face_id))?;
    let Surface::Plane(plane) = face.surface() else {
        return Err(ExtrudeError::NotPlanar { face: face_id, deviation: f64::INFINITY });
    };
    let front_solid = face.shell(FaceSide::Front).region().is_solid();
    let back_solid = face.shell(FaceSide::Back).region().is_solid();
    let mut normal = plane.frame().z().as_vec();
    if front_solid && !back_solid {
        normal = -normal;
    }
    Ok(FacePlane { point: plane.frame().origin(), normal, deviation: 0.0 })
}

/// Read the ordered boundary loops of `face_id`.
pub fn face_boundary(brep: &Brep, face_id: FaceId) -> Result<FaceBoundary, ExtrudeError> {
    let face = brep.face(face_id).ok_or(ExtrudeError::NoBoundaryLoops(face_id))?;
    let mut loops = Vec::new();
    for face_loop in face.loops() {
        let mut segments = Vec::new();
        for edge_use in face_loop.uses() {
            let edge = edge_use.edge();
            let EdgeShape::Curve { curve, interval } = edge.shape() else {
                return Err(ExtrudeError::NoCurve { face: face_id, edge: edge.id() });
            };
            segments.push(LoopSegment {
                curve: curve.clone(),
                interval: *interval,
                sense: edge_use.sense() == Sense::Forward,
                edge: edge.id(),
            });
        }
        if !segments.is_empty() {
            loops.push(BoundaryLoop { segments });
        }
    }
    if loops.is_empty() {
        return Err(ExtrudeError::NoBoundaryLoops(face_id));
    }
    Ok(FaceBoundary { loops })
}

fn project_point(frame: &Frame, p: Point3) -> Point2 {
    let d = p - frame.origin();
    Point2::new(d.dot(frame.x().as_vec()), d.dot(frame.y().as_vec()))
}

fn loop_to_segments(
    frame: &Frame,
    bloop: &BoundaryLoop,
    flip_winding: bool,
) -> Result<Vec<Segment>, ExtrudeError> {
    let mut out = Vec::new();
    let iter: Box<dyn Iterator<Item = &LoopSegment>> = if flip_winding {
        Box::new(bloop.segments.iter().rev())
    } else {
        Box::new(bloop.segments.iter())
    };
    for seg in iter {
        let forward = seg.sense ^ flip_winding;
        let t0 = if forward { seg.interval.min() } else { seg.interval.max() };
        let t1 = if forward { seg.interval.max() } else { seg.interval.min() };
        match &seg.curve {
            Curve::Line(_) => {
                let p0 = seg.curve.point(t0);
                let p1 = seg.curve.point(t1);
                out.push(Segment::Line {
                    start: project_point(frame, p0),
                    end: project_point(frame, p1),
                });
            }
            Curve::Circle(circle) => {
                let span = (seg.interval.max() - seg.interval.min()).abs();
                let centre = project_point(frame, circle.frame().origin());
                let same_axis = circle.frame().z().as_vec().dot(frame.z().as_vec()) >= 0.0;
                let sense = if forward == same_axis { Sense::Forward } else { Sense::Reversed };
                if (span - std::f64::consts::TAU).abs() < 1.0e-6 {
                    let p0 = seg.curve.point(t0);
                    let seam_v = project_point(frame, p0) - centre;
                    let seam = seam_v.normalized().unwrap_or(scx_num::vector2d::UnitVec2::X);
                    out.push(Segment::Circle { centre, radius: circle.radius().mm(), seam, sense });
                } else {
                    let p0 = seg.curve.point(t0);
                    let p1 = seg.curve.point(t1);
                    out.push(Segment::Arc {
                        centre,
                        start: project_point(frame, p0),
                        end: project_point(frame, p1),
                        sense,
                    });
                }
            }
            _ => {
                // Sample general curves into polyline segments.
                let steps = 16usize;
                let mut prev = seg.curve.point(t0);
                for i in 1..=steps {
                    let u = i as f64 / steps as f64;
                    let t = t0 + (t1 - t0) * u;
                    let next = seg.curve.point(t);
                    out.push(Segment::Line {
                        start: project_point(frame, prev),
                        end: project_point(frame, next),
                    });
                    prev = next;
                }
            }
        }
    }
    Ok(out)
}

/// A planar face of `brep` as a region on a frame whose z axis is the face's outward normal.
pub fn planar_face_region(brep: &Brep, face_id: FaceId) -> Result<(Frame, Region), ExtrudeError> {
    let plane = face_plane(brep, face_id)?;
    let boundary = face_boundary(brep, face_id)?;
    let face = brep.face(face_id).ok_or(ExtrudeError::NoSurface(face_id))?;
    let Surface::Plane(surf_plane) = face.surface() else {
        return Err(ExtrudeError::NotPlanar { face: face_id, deviation: f64::INFINITY });
    };
    let flipped = surf_plane.frame().z().as_vec().dot(plane.normal) < 0.0;
    let frame = if flipped {
        Frame::new(plane.point, plane.normal, surf_plane.frame().x().as_vec()).ok_or_else(|| {
            ExtrudeError::Kernel {
                operation: "frame",
                message: "could not construct extrusion frame".to_owned(),
            }
        })?
    } else {
        *surf_plane.frame()
    };

    let mut loops_2d = Vec::with_capacity(boundary.loops.len());
    for bloop in &boundary.loops {
        loops_2d.push(loop_to_segments(&frame, bloop, flipped)?);
    }
    let outer = loops_2d.remove(0);
    let holes = loops_2d;

    let doc = nodecraft_kernel_profile::document();
    let region = Region::new(outer, holes, doc.resolution()).map_err(|error| {
        ExtrudeError::Kernel { operation: "scx_planar::Region::new", message: error.to_string() }
    })?;
    Ok((frame, region))
}

/// Extrude a planar face of `brep` along its outward normal by `amount` (mm).
pub fn extrude_planar_face_exact(
    brep: &Brep,
    face_id: FaceId,
    amount: f64,
) -> Result<Brep, ExtrudeError> {
    if !amount.is_finite() || amount.abs() <= 1.0e-12 {
        return Err(ExtrudeError::InvalidDistance(amount));
    }
    let (frame, region) = planar_face_region(brep, face_id)?;
    let (start, end) = if amount >= 0.0 { (0.0, amount) } else { (amount, 0.0) };
    let span = scx_make::Span::new(Length::from_mm(start), Length::from_mm(end));
    let made = with_cx(|cx| scx_make::extrude(&region, &frame, span, cx)).map_err(|error| {
        ExtrudeError::Kernel { operation: "scx_make::extrude", message: error.to_string() }
    })?;
    Ok(Brep::new(made.body))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extrude_box_face_doubles_volume() {
        let made = with_cx(|cx| {
            scx_make::block(
                &Frame::WORLD,
                [Length::from_mm(10.0), Length::from_mm(4.0), Length::from_mm(20.0)],
                cx,
            )
        })
        .expect("box");
        let brep = Brep::new(made.body);
        let top = made.faces.top;
        let extruded = extrude_planar_face_exact(&brep, top, 5.0).expect("extrude");
        let vol = nodecraft_layers::kernel_volume(&extruded).expect("volume");
        assert!((vol - 200.0).abs() < 1.0e-3, "got {vol}");
    }
}
