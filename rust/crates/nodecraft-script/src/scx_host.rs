//! Runtime-agnostic handle-based modeling host over `ScxSession` (`Kernel`).
//!
//! Script runtimes (such as Rhai) and procedural modeling nodes interact with
//! `ScxHost` using lightweight `BodyHandle` indices while `SolidBody` values
//! and kernel scratch state stay owned on the worker thread.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use nodecraft_exact::{Affine3, affine_to_scx};
use nodecraft_solidcore::scx_num::budget::Budget;
use nodecraft_solidcore::scx_paths;
use nodecraft_solidcore::{
    BlendFaceKind, Brep, CheckLevel, OpKind, SessionError, SolidBody, cancel, map_scx_error,
    scx_nurbs::Approach,
};
use scx_blend::{BlendAsk, BlendOptions, Chamfer, Size};
use scx_boolean::BooleanOp;
use scx_brep::op::{Removal, WarningKind};
use scx_brep::{CellSides, EdgeId, Face, FaceId, FaceSide, UvSide};
use scx_make::Span;
use scx_num::extent1d::Extent1d;
use scx_num::extent2d::Extent2d;
use scx_num::frame::Frame;
use scx_num::math::Affine;
use scx_num::units::Length;
use scx_num::vector2d::Point2;
use scx_num::vector3d::{Point3, Vec3};
use scx_planar::{Region, Segment};
use scx_surface::SurfaceJets;
use scx_surface::blend::Section;

use crate::Kernel;

/// 0-based index into a [`ScxHost`]'s body table.
pub type BodyHandle = usize;

/// A sampled point and unit outward surface normal on a solid body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSample {
    pub point: [f64; 3],
    pub normal: [f64; 3],
}

enum BlendKind {
    Fillet(f64),
    Chamfer(f64),
}

#[derive(Clone, Copy)]
enum RevolveMode {
    Polyline,
    Spline,
    SingleBezier,
}

enum KernelSlot<'a> {
    Borrowed(&'a mut Kernel),
    Owned(Kernel),
}

impl KernelSlot<'_> {
    fn as_mut(&mut self) -> &mut Kernel {
        match self {
            Self::Borrowed(kernel) => kernel,
            Self::Owned(kernel) => kernel,
        }
    }
}

/// Handle-based exact CAD host over a persistent worker [`Kernel`].
pub struct ScxHost<'a> {
    kernel: KernelSlot<'a>,
    bodies: Vec<SolidBody>,
    paths: Vec<crate::ScriptPath>,
    inputs: Vec<BodyHandle>,
    named_inputs: BTreeMap<String, Vec<BodyHandle>>,
    warnings: Vec<String>,
}

/// Owned [`ScxHost`] holding an owned [`Kernel`] so `'static` script runtimes
/// (such as Rhai) can share it across callbacks and restore the persistent
/// [`Kernel`] to the worker afterward.
pub struct OwnedScxHost {
    host: ScxHost<'static>,
}

impl OwnedScxHost {
    /// Create an owned host taking `kernel` and registering `input_bodies` as handles `0..N` under `"shape"`.
    #[must_use]
    pub fn new(kernel: Kernel, input_bodies: Vec<SolidBody>) -> Self {
        Self { host: ScxHost::from_slot(KernelSlot::Owned(kernel), input_bodies) }
    }

    /// Create an owned host taking `kernel` and registering `named_inputs` in order.
    #[must_use]
    pub fn with_named_inputs(kernel: Kernel, named_inputs: Vec<(String, Vec<SolidBody>)>) -> Self {
        Self { host: ScxHost::from_named_slot(KernelSlot::Owned(kernel), named_inputs) }
    }

    /// Recover the owned [`Kernel`] after script execution finishes.
    #[must_use]
    pub fn into_kernel(self) -> Kernel {
        match self.host.kernel {
            KernelSlot::Owned(kernel) => kernel,
            KernelSlot::Borrowed(_) => unreachable!("OwnedScxHost always owns its Kernel"),
        }
    }
}

impl std::ops::Deref for OwnedScxHost {
    type Target = ScxHost<'static>;

    fn deref(&self) -> &Self::Target {
        &self.host
    }
}

impl std::ops::DerefMut for OwnedScxHost {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.host
    }
}

impl<'a> ScxHost<'a> {
    fn from_named_slot(
        kernel: KernelSlot<'a>,
        named_input_bodies: Vec<(String, Vec<SolidBody>)>,
    ) -> Self {
        let total: usize = named_input_bodies.iter().map(|(_, bodies)| bodies.len()).sum();
        let mut bodies = Vec::with_capacity(total);
        let mut inputs = Vec::with_capacity(total);
        let mut named_inputs: BTreeMap<String, Vec<BodyHandle>> = BTreeMap::new();
        for (port, port_bodies) in named_input_bodies {
            let entry = named_inputs.entry(port).or_default();
            for body in port_bodies {
                let handle = bodies.len();
                bodies.push(body);
                inputs.push(handle);
                entry.push(handle);
            }
        }
        Self { kernel, bodies, paths: Vec::new(), inputs, named_inputs, warnings: Vec::new() }
    }

    /// Emit a live 3D curve/path from a script so downstream surfacing, sweep,
    /// pipe, trim, or curve-pattern nodes can consume it directly.
    pub fn emit_path(
        &mut self,
        points: Vec<[f64; 3]>,
        fit_points: Option<Vec<[f64; 3]>>,
    ) -> Result<(), String> {
        if points.len() < 2 {
            return Err("script path requires at least 2 3D points".into());
        }
        if points.iter().any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite()) {
            return Err("script path points must be finite numbers".into());
        }
        self.paths.push(crate::ScriptPath { points, fit_points });
        Ok(())
    }

    #[must_use]
    pub fn has_paths(&self) -> bool {
        !self.paths.is_empty()
    }

    pub fn take_paths(&mut self) -> Vec<crate::ScriptPath> {
        std::mem::take(&mut self.paths)
    }

    fn from_slot(kernel: KernelSlot<'a>, input_bodies: Vec<SolidBody>) -> Self {
        Self::from_named_slot(kernel, vec![("shape".to_owned(), input_bodies)])
    }

    /// Create a host borrowing `kernel` and registering `input_bodies` as handles `0..N` under `"shape"`.
    #[must_use]
    pub fn new(kernel: &'a mut Kernel, input_bodies: Vec<SolidBody>) -> Self {
        Self::from_slot(KernelSlot::Borrowed(kernel), input_bodies)
    }

    /// Create a host borrowing `kernel` and registering `named_inputs` in order.
    #[must_use]
    pub fn with_named_inputs(
        kernel: &'a mut Kernel,
        named_inputs: Vec<(String, Vec<SolidBody>)>,
    ) -> Self {
        Self::from_named_slot(KernelSlot::Borrowed(kernel), named_inputs)
    }

    fn check_cancelled(&self) -> Result<(), String> {
        if cancel::current_stop().is_set() {
            return Err("cancelled".to_owned());
        }
        Ok(())
    }

    fn body(&self, handle: BodyHandle) -> Result<&SolidBody, String> {
        self.bodies.get(handle).ok_or_else(|| {
            format!("body handle {handle} is out of bounds (have {} bodies)", self.bodies.len())
        })
    }

    fn push_body(&mut self, body: SolidBody) -> BodyHandle {
        let handle = self.bodies.len();
        self.bodies.push(body);
        handle
    }

    /// Push a [`SolidBody`] constructed outside `ScxHost` and return its [`BodyHandle`].
    pub fn push_external_body(&mut self, body: SolidBody) -> BodyHandle {
        self.push_body(body)
    }

    // -------------------------------------------------------------------------
    // Inputs & Outputs
    // -------------------------------------------------------------------------

    /// Number of upstream input bodies registered on this host.
    #[must_use]
    pub fn input_count(&self) -> usize {
        self.inputs.len()
    }

    /// Resolve the `index`-th upstream input body to its [`BodyHandle`].
    pub fn input_body(&self, index: usize) -> Result<BodyHandle, String> {
        self.inputs.get(index).copied().ok_or_else(|| {
            format!("input body index {index} is out of bounds (have {} inputs)", self.inputs.len())
        })
    }

    /// Whether named input `port` has at least one connected body.
    #[must_use]
    pub fn has_input(&self, port: &str) -> bool {
        self.named_inputs.get(port).is_some_and(|handles| !handles.is_empty())
    }

    /// Resolve the first upstream body connected to named input `port`.
    pub fn input_by_name(&self, port: &str) -> Result<BodyHandle, String> {
        self.named_inputs
            .get(port)
            .and_then(|handles| handles.first().copied())
            .ok_or_else(|| format!("script input port '{port}' has no connected body"))
    }

    /// Resolve all upstream bodies connected to named input `port` (empty if unconnected).
    #[must_use]
    pub fn inputs_by_name(&self, port: &str) -> Vec<BodyHandle> {
        self.named_inputs.get(port).cloned().unwrap_or_default()
    }

    /// Total number of bodies currently stored in this host.
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Clone a body handle into a new independent handle (O(1) `Arc`-backed clone).
    pub fn clone_body(&mut self, handle: BodyHandle) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        let cloned = self.body(handle)?.clone();
        Ok(self.push_body(cloned))
    }

    /// Collect the bodies for `handles` in order as node outputs.
    pub fn take_outputs(&self, handles: &[BodyHandle]) -> Result<Vec<SolidBody>, String> {
        let mut out = Vec::with_capacity(handles.len());
        for &handle in handles {
            out.push(self.body(handle)?.clone());
        }
        Ok(out)
    }

    /// Drain all accumulated user-facing warnings from this host.
    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.warnings)
    }

    // -------------------------------------------------------------------------
    // Primitives
    // -------------------------------------------------------------------------

    /// Create an axis-aligned box centered at the origin `(0, 0, 0)` with extents `(length, width, height)` in mm.
    pub fn make_box(&mut self, length: f64, width: f64, height: f64) -> Result<BodyHandle, String> {
        self.make_box_at(0.0, 0.0, 0.0, length, width, height)
    }

    /// Create an axis-aligned box centered at `(cx, cy, cz)` with extents `(length, width, height)` in mm.
    pub fn make_box_at(
        &mut self,
        cx: f64,
        cy: f64,
        cz: f64,
        length: f64,
        width: f64,
        height: f64,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        validate_positive("box dimensions", &[length, width, height])?;
        let frame = frame_at(cx - length * 0.5, cy - width * 0.5, cz - height * 0.5)?;
        let made = self
            .kernel
            .as_mut()
            .with_cx(|cx| {
                scx_make::block(
                    &frame,
                    [Length::from_mm(length), Length::from_mm(width), Length::from_mm(height)],
                    cx,
                )
            })
            .map_err(|error| error.to_string())?;
        Ok(self.push_body(SolidBody::new(Brep::new(made.body))))
    }

    /// Create a cylinder along Z centered at the origin `(0, 0, 0)` with `radius` and `height` in mm.
    pub fn make_cylinder(&mut self, radius: f64, height: f64) -> Result<BodyHandle, String> {
        self.make_cylinder_at(0.0, 0.0, 0.0, radius, height)
    }

    /// Create a cylinder along Z centered at `(cx, cy, cz)` with `radius` and `height` in mm.
    pub fn make_cylinder_at(
        &mut self,
        cx: f64,
        cy: f64,
        cz: f64,
        radius: f64,
        height: f64,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        validate_positive("cylinder dimensions", &[radius, height])?;
        let frame = frame_at(cx, cy, cz - height * 0.5)?;
        let made = self
            .kernel
            .as_mut()
            .with_cx(|cx| {
                scx_make::cylinder(&frame, Length::from_mm(radius), Length::from_mm(height), cx)
            })
            .map_err(|error| error.to_string())?;
        Ok(self.push_body(SolidBody::new(Brep::new(made.body))))
    }

    /// Create a sphere centered at the origin `(0, 0, 0)` with `radius` in mm.
    pub fn make_sphere(&mut self, radius: f64) -> Result<BodyHandle, String> {
        self.make_sphere_at(0.0, 0.0, 0.0, radius)
    }

    /// Create a sphere centered at `(cx, cy, cz)` with `radius` in mm.
    pub fn make_sphere_at(
        &mut self,
        cx: f64,
        cy: f64,
        cz: f64,
        radius: f64,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        validate_positive("sphere radius", &[radius])?;
        let frame = frame_at(cx, cy, cz)?;
        let made = self
            .kernel
            .as_mut()
            .with_cx(|cx| scx_make::sphere(&frame, Length::from_mm(radius), cx))
            .map_err(|error| error.to_string())?;
        Ok(self.push_body(SolidBody::new(Brep::new(made.body))))
    }

    /// Create a cone/frustum along Z centered at the origin (`z` in `[-height/2, height/2]`).
    pub fn make_cone(
        &mut self,
        bottom_radius: f64,
        top_radius: f64,
        height: f64,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        validate_finite("cone radii", &[bottom_radius, top_radius])?;
        if bottom_radius < 0.0 || top_radius < 0.0 || (bottom_radius == 0.0 && top_radius == 0.0) {
            return Err(
                "cone radii must be non-negative and at least one radius must be positive".into()
            );
        }
        validate_positive("cone height", &[height])?;
        let frame = frame_at(0.0, 0.0, -height * 0.5)?;
        let made = self
            .kernel
            .as_mut()
            .with_cx(|cx| {
                scx_make::cone(
                    &frame,
                    [Length::from_mm(bottom_radius), Length::from_mm(top_radius)],
                    Length::from_mm(height),
                    cx,
                )
            })
            .map_err(|error| error.to_string())?;
        Ok(self.push_body(SolidBody::new(Brep::new(made.body))))
    }

    /// Create a torus centered at the origin in the XY plane.
    pub fn make_torus(
        &mut self,
        major_radius: f64,
        minor_radius: f64,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        validate_positive("torus radii", &[major_radius, minor_radius])?;
        let made = self
            .kernel
            .as_mut()
            .with_cx(|cx| {
                scx_make::torus(
                    &Frame::WORLD,
                    Length::from_mm(major_radius),
                    Length::from_mm(minor_radius),
                    cx,
                )
            })
            .map_err(|error| error.to_string())?;
        Ok(self.push_body(SolidBody::new(Brep::new(made.body))))
    }

    /// Extrude a closed 2D XY analytic profile (`Segment::Line`, `Segment::Arc`,
    /// `Segment::Circle`, etc.) from `z = 0.0` to `z = height` along `+Z`.
    pub fn extrude_segments(
        &mut self,
        segments: Vec<Segment>,
        height: f64,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        validate_positive("extrude height", &[height])?;
        if segments.is_empty() {
            return Err("extrude_segments requires at least one segment".into());
        }
        let doc = nodecraft_kernel_profile::document();
        let region = Region::new_collapsing(segments, Vec::new(), doc.resolution())
            .map_err(|error| format!("extrude_segments region: {error}"))?;
        let span = Span::new(Length::from_mm(0.0), Length::from_mm(height));
        let made = self
            .kernel
            .as_mut()
            .with_cx(|cx| scx_make::extrude(&region, &Frame::WORLD, span, cx))
            .map_err(|error| map_scx_error(OpKind::Extrude, error.kind(), &error).to_string())?;
        Ok(self.push_body(SolidBody::new(Brep::new(made.body))))
    }

    /// Extrude a closed 2D XY polygon from `z = 0.0` to `z = height` along `+Z`.
    ///
    /// Both counter-clockwise and clockwise point orders are accepted; clockwise
    /// inputs are reversed automatically to satisfy `scx_planar::Region` winding.
    pub fn extrude_polygon(
        &mut self,
        points: &[[f64; 2]],
        height: f64,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        validate_positive("extrude height", &[height])?;
        if points.len() < 3 {
            return Err("extrude_polygon requires at least 3 points".into());
        }
        for (idx, pt) in points.iter().enumerate() {
            if !(pt[0].is_finite() && pt[1].is_finite()) {
                return Err(format!("extrude_polygon point {idx} is not finite"));
            }
        }
        let mut signed_area_2 = 0.0;
        for i in 0..points.len() {
            let a = points[i];
            let b = points[(i + 1) % points.len()];
            signed_area_2 += a[0] * b[1] - b[0] * a[1];
        }
        if signed_area_2.abs() <= 1.0e-12 {
            return Err("extrude_polygon profile is degenerate (zero area)".into());
        }

        let mut ordered: Vec<[f64; 2]> = points.to_vec();
        if signed_area_2 < 0.0 {
            ordered.reverse();
        }
        let segments: Vec<Segment> = (0..ordered.len())
            .map(|i| {
                let a = ordered[i];
                let b = ordered[(i + 1) % ordered.len()];
                Segment::line(Point2::new(a[0], a[1]), Point2::new(b[0], b[1]))
            })
            .collect();
        self.extrude_segments(segments, height)
    }

    // -------------------------------------------------------------------------
    // Transforms
    // -------------------------------------------------------------------------

    fn transform_body(
        &mut self,
        handle: BodyHandle,
        affine: Affine,
        preserve_proof: bool,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        let source = self.body(handle)?;
        let doc = nodecraft_kernel_profile::document();
        let mut draft = source.brep().inner().edit();
        draft.transform(&affine, &doc).map_err(|error| error.to_string())?;
        let (transformed, _changes) = draft.finish(&doc).map_err(|error| error.to_string())?;
        let result = SolidBody::new(source.brep().with_inner(transformed));
        if preserve_proof {
            result.carry_proof_from(source);
        }
        Ok(self.push_body(result))
    }

    /// Translate a body by `(x, y, z)` in mm, returning a new handle.
    pub fn translate(
        &mut self,
        handle: BodyHandle,
        x: f64,
        y: f64,
        z: f64,
    ) -> Result<BodyHandle, String> {
        validate_finite("translation", &[x, y, z])?;
        let affine = affine_to_scx(Affine3::from_place([x, y, z], [0.0; 3]));
        self.transform_body(handle, affine, true)
    }

    /// Rotate a body by Euler XYZ angles `(rx, ry, rz)` in degrees around the origin, returning a new handle.
    pub fn rotate_deg(
        &mut self,
        handle: BodyHandle,
        rx: f64,
        ry: f64,
        rz: f64,
    ) -> Result<BodyHandle, String> {
        validate_finite("rotation", &[rx, ry, rz])?;
        let affine = affine_to_scx(Affine3::from_rotation([rx, ry, rz]));
        self.transform_body(handle, affine, true)
    }

    /// Uniformly scale a body about the origin by `factor`, returning a new handle.
    pub fn scale(&mut self, handle: BodyHandle, factor: f64) -> Result<BodyHandle, String> {
        validate_positive("scale factor", &[factor])?;
        let affine = affine_to_scx(Affine3::from_scale(factor));
        self.transform_body(handle, affine, false)
    }

    /// Non-uniformly scale a body about the origin by `(sx, sy, sz)`, returning a new handle.
    pub fn scale_xyz(
        &mut self,
        handle: BodyHandle,
        sx: f64,
        sy: f64,
        sz: f64,
    ) -> Result<BodyHandle, String> {
        validate_positive("scale factors", &[sx, sy, sz])?;
        let affine = Affine::from_axes(
            Vec3::new(sx, 0.0, 0.0),
            Vec3::new(0.0, sy, 0.0),
            Vec3::new(0.0, 0.0, sz),
            Point3::ORIGIN,
        );
        self.transform_body(handle, affine, false)
    }

    /// Revolve a single smooth Bézier 2D `[r, z]` curve (`r >= 0`) around the
    /// Z-axis by `angle_deg` degrees, producing ONE seamless face with zero
    /// internal horizontal ring edges.
    pub fn revolve_bezier(
        &mut self,
        controls: &[[f64; 2]],
        angle_deg: f64,
    ) -> Result<BodyHandle, String> {
        self.revolve_2d(controls, angle_deg, RevolveMode::SingleBezier)
    }

    /// Revolve a 2D `[r, z]` polyline (`r >= 0`) around the Z-axis by `angle_deg`
    /// degrees (`360.0` for a full solid of revolution). Open profiles are
    /// closed automatically along the Z-axis (`r = 0`).
    pub fn revolve_profile(
        &mut self,
        points: &[[f64; 2]],
        angle_deg: f64,
    ) -> Result<BodyHandle, String> {
        self.revolve_2d(points, angle_deg, RevolveMode::Polyline)
    }

    /// Revolve a smooth cubic-spline 2D `[r, z]` profile (`r >= 0`) around the
    /// Z-axis by `angle_deg` degrees (`360.0` for a full solid of revolution),
    /// producing a single seamless G1/G2 NURBS surface of revolution.
    pub fn revolve_spline(
        &mut self,
        points: &[[f64; 2]],
        angle_deg: f64,
    ) -> Result<BodyHandle, String> {
        self.revolve_2d(points, angle_deg, RevolveMode::Spline)
    }

    fn revolve_2d(
        &mut self,
        points: &[[f64; 2]],
        angle_deg: f64,
        mode: RevolveMode,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        if points.len() < 2 {
            return Err("revolve profile requires at least 2 [r, z] points".into());
        }
        for p in points {
            validate_finite("revolve point", p)?;
            if p[0] < -1.0e-9 {
                return Err(format!("revolve radius must be >= 0 (got {})", p[0]));
            }
        }
        if !angle_deg.is_finite() || angle_deg.abs() <= 1.0e-6 {
            return Err("revolve angle must be non-zero".into());
        }
        let turn = if angle_deg.abs() >= 360.0 - 1.0e-6 {
            scx_make::Turn::Full
        } else {
            let rad = angle_deg.to_radians();
            if rad > 0.0 {
                scx_make::Turn::Partial { from: 0.0, to: rad }
            } else {
                scx_make::Turn::Partial { from: rad, to: 0.0 }
            }
        };

        let mut pts: Vec<[f64; 2]> = points.iter().map(|p| [p[0].max(0.0), p[1]]).collect();
        // Ensure profile runs bottom-to-top (increasing Z) so closing along the
        // axis produces a clean CCW loop in the (+X = r, +Y = z) revolution plane.
        if pts.last().unwrap()[1] < pts[0][1] {
            pts.reverse();
        }
        let doc = nodecraft_kernel_profile::document();
        let mut segs: Vec<Segment> = Vec::new();
        let p_first = pts[0];
        let p_last = *pts.last().unwrap();

        // Bottom cap from axis (0, z_first) -> (r_first, z_first) if needed.
        if p_first[0] > 1.0e-6 {
            segs.push(Segment::line(
                Point2::new(0.0, p_first[1]),
                Point2::new(p_first[0], p_first[1]),
            ));
        }

        // Outer profile curve (single Bezier = 1 seamless face, spline spans, or polyline).
        match mode {
            RevolveMode::SingleBezier if pts.len() == 4 => {
                let seg2 = scx_profile::Seg2::Cubic {
                    p0: Point2::new(pts[0][0], pts[0][1]),
                    p1: Point2::new(pts[1][0], pts[1][1]),
                    p2: Point2::new(pts[2][0], pts[2][1]),
                    p3: Point2::new(pts[3][0], pts[3][1]),
                };
                segs.push(
                    Segment::from_loose(&seg2, doc.resolution())
                        .map_err(|e| format!("revolve bezier segment: {e:?}"))?,
                );
            }
            RevolveMode::SingleBezier if pts.len() >= 3 => {
                let ctrl: Vec<Point2> = pts.iter().map(|p| Point2::new(p[0], p[1])).collect();
                let bez = scx_profile::Bezier::new(&ctrl)
                    .map_err(|e| format!("revolve_bezier: {e:?}"))?;
                let seg2 = scx_profile::Seg2::Bezier(bez);
                segs.push(
                    Segment::from_loose(&seg2, doc.resolution())
                        .map_err(|e| format!("revolve bezier segment: {e:?}"))?,
                );
            }
            RevolveMode::Spline if pts.len() >= 3 => {
                let n = pts.len();
                for i in 0..(n - 1) {
                    let p0 = pts[i];
                    let p3 = pts[i + 1];
                    let prev = if i == 0 { p0 } else { pts[i - 1] };
                    let next = if i + 2 >= n { p3 } else { pts[i + 2] };
                    let t0 = [(p3[0] - prev[0]) / 6.0, (p3[1] - prev[1]) / 6.0];
                    let t1 = [(next[0] - p0[0]) / 6.0, (next[1] - p0[1]) / 6.0];
                    let c1 = [(p0[0] + t0[0]).max(0.0), p0[1] + t0[1]];
                    let c2 = [(p3[0] - t1[0]).max(0.0), p3[1] - t1[1]];
                    let seg2 = scx_profile::Seg2::Cubic {
                        p0: Point2::new(p0[0], p0[1]),
                        p1: Point2::new(c1[0], c1[1]),
                        p2: Point2::new(c2[0], c2[1]),
                        p3: Point2::new(p3[0], p3[1]),
                    };
                    segs.push(
                        Segment::from_loose(&seg2, doc.resolution())
                            .map_err(|e| format!("revolve spline segment: {e:?}"))?,
                    );
                }
            }
            _ => {
                for i in 0..(pts.len() - 1) {
                    segs.push(Segment::line(
                        Point2::new(pts[i][0], pts[i][1]),
                        Point2::new(pts[i + 1][0], pts[i + 1][1]),
                    ));
                }
            }
        }

        // Top cap from (r_last, z_last) -> axis (0, z_last) if needed.
        if p_last[0] > 1.0e-6 {
            segs.push(Segment::line(
                Point2::new(p_last[0], p_last[1]),
                Point2::new(0.0, p_last[1]),
            ));
        }

        // Closing segment down the Z-axis from (0, z_last) -> (0, z_first).
        if (p_last[1] - p_first[1]).abs() > 1.0e-6 {
            segs.push(Segment::line(Point2::new(0.0, p_last[1]), Point2::new(0.0, p_first[1])));
        }

        let region = Region::new_collapsing(segs, Vec::new(), doc.resolution())
            .map_err(|e| format!("revolve region: {e}"))?;
        // Frame with +X = world +X (radius), +Y = world +Z (axis), +Z = world -Y.
        let rev_frame = Frame::new(Point3::ORIGIN, Vec3::new(0.0, -1.0, 0.0), Vec3::X)
            .ok_or_else(|| "revolve: degenerate frame".to_owned())?;
        let made = self
            .kernel
            .as_mut()
            .with_cx(|cx| scx_make::revolve(&region, &rev_frame, turn, cx))
            .map_err(|e| format!("revolve: {e}"))?;
        Ok(self.push_body(SolidBody::new(Brep::new(made.body))))
    }

    /// Loft a smooth B-rep solid through horizontal circular stations `[cx, cy, z, radius]`.
    pub fn loft_circles(&mut self, stations: &[[f64; 4]]) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        if stations.len() < 2 {
            return Err("loft_circles requires at least 2 stations".into());
        }
        let doc = nodecraft_kernel_profile::document();
        let mut sections = Vec::with_capacity(stations.len());
        for st in stations {
            validate_finite("loft station", st)?;
            validate_positive("loft radius", &[st[3]])?;
            let frame = Frame::new(Point3::new(st[0], st[1], st[2]), Vec3::Z, Vec3::X)
                .ok_or_else(|| "loft_circles: degenerate frame".to_owned())?;
            let r = st[3];
            let segs = vec![
                Segment::from_loose(
                    &scx_profile::Seg2::Arc {
                        centre: Point2::new(0.0, 0.0),
                        radius: r,
                        start: 0.0,
                        sweep: std::f64::consts::PI,
                    },
                    doc.resolution(),
                )
                .map_err(|e| format!("loft semicircle 1: {e:?}"))?,
                Segment::from_loose(
                    &scx_profile::Seg2::Arc {
                        centre: Point2::new(0.0, 0.0),
                        radius: r,
                        start: std::f64::consts::PI,
                        sweep: std::f64::consts::PI,
                    },
                    doc.resolution(),
                )
                .map_err(|e| format!("loft semicircle 2: {e:?}"))?,
            ];
            sections.push(scx_make::loft::Section::new(frame, segs));
        }
        let made = self
            .kernel
            .as_mut()
            .with_cx(|cx| scx_make::loft::loft(&sections, &scx_make::loft::Loft::new(), cx))
            .map_err(|e| format!("loft_circles: {e}"))?;
        Ok(self.push_body(SolidBody::new(Brep::new(made.body))))
    }

    /// Sweep a smooth circular tube of `radius` along a 3D spline through `points`.
    pub fn pipe(&mut self, points: &[[f64; 3]], radius: f64) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        if points.len() < 2 {
            return Err("pipe requires at least 2 3D points".into());
        }
        validate_positive("pipe radius", &[radius])?;
        for p in points {
            validate_finite("pipe point", p)?;
        }
        let doc = nodecraft_kernel_profile::document();
        let circle_segs = vec![
            Segment::from_loose(
                &scx_profile::Seg2::Arc {
                    centre: Point2::new(0.0, 0.0),
                    radius,
                    start: 0.0,
                    sweep: std::f64::consts::PI,
                },
                doc.resolution(),
            )
            .map_err(|e| format!("pipe profile 1: {e:?}"))?,
            Segment::from_loose(
                &scx_profile::Seg2::Arc {
                    centre: Point2::new(0.0, 0.0),
                    radius,
                    start: std::f64::consts::PI,
                    sweep: std::f64::consts::PI,
                },
                doc.resolution(),
            )
            .map_err(|e| format!("pipe profile 2: {e:?}"))?,
        ];
        let region = Region::new_collapsing(circle_segs, Vec::new(), doc.resolution())
            .map_err(|e| format!("pipe profile region: {e}"))?;

        let fit: Vec<Point3> = points.iter().map(|p| Point3::new(p[0], p[1], p[2])).collect();
        let a = fit[0];
        let b = *fit.last().unwrap();
        let chord = b - a;
        let len = chord.length();
        if len <= 1.0e-7 {
            return Err("pipe endpoints are coincident".into());
        }
        let is_collinear = fit.len() == 2 || {
            let dir = chord * (1.0 / len);
            let tol = (1.0e-6 * len).max(1.0e-7);
            fit[1..fit.len() - 1].iter().all(|&p| {
                let v = p - a;
                (v - dir * v.dot(dir)).length() <= tol
            })
        };
        let pieces = if is_collinear {
            vec![scx_paths::PathPiece::Segs(vec![scx_paths::PathSeg::Line { a, b }])]
        } else {
            vec![scx_paths::PathPiece::Spline { fit, reversed: false }]
        };
        let point_path = scx_paths::PointPath { pieces };
        let p0 = Point3::new(points[0][0], points[0][1], points[0][2]);
        let p1 = Point3::new(points[1][0], points[1][1], points[1][2]);
        let mut tangent = Vec3::new(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
        let tlen = tangent.length();
        if tlen <= 1.0e-9 {
            return Err("pipe first segment is degenerate".into());
        }
        tangent = tangent * (1.0 / tlen);
        let ref_up = if tangent.dot(Vec3::Z).abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let x_axis = ref_up.cross(tangent);
        let x_len = x_axis.length();
        let frame = Frame::new(p0, tangent, x_axis * (1.0 / x_len))
            .ok_or_else(|| "pipe: degenerate start frame".to_owned())?;
        let path_frame = scx_make::PathFrame::Shaped(scx_make::Shape {
            orientation: scx_make::Orientation::Perpendicular,
            twist: 0.0,
            end_scale: 1.0,
        });
        let mut budget = Budget::unlimited();
        let made = self
            .kernel
            .as_mut()
            .with_cx(|cx| {
                scx_paths::sweep_point_path_with(
                    &region,
                    &[],
                    &frame,
                    &point_path,
                    &path_frame,
                    scx_paths::SweepFold::Allow,
                    cx,
                    &mut budget,
                )
            })
            .map_err(|e| format!("pipe: {e:?}"))?;
        Ok(self.push_body(SolidBody::new(Brep::new(made.body))))
    }

    /// Mirror a body across the plane through the origin with normal `(nx, ny, nz)`, returning a new handle.
    pub fn mirror(
        &mut self,
        handle: BodyHandle,
        nx: f64,
        ny: f64,
        nz: f64,
    ) -> Result<BodyHandle, String> {
        validate_finite("mirror normal", &[nx, ny, nz])?;
        let norm_sq = nx * nx + ny * ny + nz * nz;
        if norm_sq <= 1.0e-24 {
            return Err("mirror normal must be non-zero".into());
        }
        let affine = Affine::reflection(Point3::ORIGIN, Vec3::new(nx, ny, nz))
            .map_err(|error| error.to_string())?;
        self.transform_body(handle, affine, false)
    }

    /// Place a body so its local origin moves to `point` and local `+Z` aligns with `normal`.
    pub fn place_on_normal(
        &mut self,
        handle: BodyHandle,
        point: [f64; 3],
        normal: [f64; 3],
    ) -> Result<BodyHandle, String> {
        validate_finite("place_on_normal point", &point)?;
        validate_finite("place_on_normal normal", &normal)?;
        let z_axis = normalize_vec3(Vec3::new(normal[0], normal[1], normal[2]))
            .ok_or_else(|| "place_on_normal normal must be non-zero".to_owned())?;
        let xy_sq = z_axis.x * z_axis.x + z_axis.y * z_axis.y;
        let (x_axis, y_axis, z_axis) = if xy_sq <= 1.0e-24 {
            if z_axis.z >= 0.0 {
                (Vec3::X, Vec3::Y, Vec3::Z)
            } else {
                (Vec3::X, Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 0.0, -1.0))
            }
        } else if z_axis.z.abs() >= 0.9 {
            let y_axis = normalize_vec3(z_axis.cross(Vec3::X))
                .ok_or_else(|| "place_on_normal failed to build basis".to_owned())?;
            let x_axis = normalize_vec3(y_axis.cross(z_axis))
                .ok_or_else(|| "place_on_normal failed to build basis".to_owned())?;
            (x_axis, y_axis, z_axis)
        } else {
            let x_axis = normalize_vec3(Vec3::Z.cross(z_axis))
                .ok_or_else(|| "place_on_normal failed to build basis".to_owned())?;
            let y_axis = normalize_vec3(z_axis.cross(x_axis))
                .ok_or_else(|| "place_on_normal failed to build basis".to_owned())?;
            (x_axis, y_axis, z_axis)
        };
        let affine =
            Affine::from_axes(x_axis, y_axis, z_axis, Point3::new(point[0], point[1], point[2]));
        self.transform_body(handle, affine, true)
    }

    // -------------------------------------------------------------------------
    // Booleans
    // -------------------------------------------------------------------------

    fn boolean_pair(
        &mut self,
        a: BodyHandle,
        b: BodyHandle,
        op: BooleanOp,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        let a_body = self.body(a)?.clone();
        let b_body = self.body(b)?.clone();
        let result = crate::scx_ops::boolean_outcome(self.kernel.as_mut(), &a_body, &b_body, op)
            .map_err(|error| error.to_string())?
            .ok_or_else(|| "boolean operation produced an empty body".to_owned())?;
        Ok(self.push_body(result))
    }

    /// Boolean union of `a` and `b`.
    pub fn union(&mut self, a: BodyHandle, b: BodyHandle) -> Result<BodyHandle, String> {
        self.boolean_pair(a, b, BooleanOp::Union)
    }

    /// Boolean subtraction `a - b`.
    pub fn subtract(&mut self, a: BodyHandle, b: BodyHandle) -> Result<BodyHandle, String> {
        self.boolean_pair(a, b, BooleanOp::Subtract)
    }

    /// Boolean intersection of `a` and `b`.
    pub fn intersect(&mut self, a: BodyHandle, b: BodyHandle) -> Result<BodyHandle, String> {
        self.boolean_pair(a, b, BooleanOp::Intersect)
    }

    /// Boolean union of all bodies in `handles`.
    pub fn union_all(&mut self, handles: &[BodyHandle]) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        if handles.is_empty() {
            return Err("union_all requires at least one body".into());
        }
        let mut bodies = Vec::with_capacity(handles.len());
        for &handle in handles {
            bodies.push(self.body(handle)?.clone());
        }
        let result = crate::scx_ops::union_all(self.kernel.as_mut(), &bodies)
            .map_err(|error| error.to_string())?;
        Ok(self.push_body(result))
    }

    /// Boolean subtraction of all `tools` from `target` in one `boolean_all` call.
    pub fn subtract_all(
        &mut self,
        target: BodyHandle,
        tools: &[BodyHandle],
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        let target_body = self.body(target)?.clone();
        if tools.is_empty() {
            return Ok(self.push_body(target_body));
        }
        let mut tool_bodies = Vec::with_capacity(tools.len());
        for &handle in tools {
            tool_bodies.push(self.body(handle)?.clone());
        }
        match crate::scx_ops::subtract_all(self.kernel.as_mut(), &target_body, &tool_bodies) {
            Ok(Some(body)) => Ok(self.push_body(body)),
            Ok(None) => Err("boolean subtract produced empty geometry".into()),
            Err(error) => Err(error.to_string()),
        }
    }

    // -------------------------------------------------------------------------
    // Features
    // -------------------------------------------------------------------------

    fn all_edge_ids(&self, handle: BodyHandle) -> Result<Vec<EdgeId>, String> {
        let brep = self.body(handle)?.brep();
        let all: Vec<EdgeId> = brep.edges().map(|edge| edge.id()).collect();
        if all.is_empty() {
            return Err("body has no edges".into());
        }
        let stop = cancel::current_stop();
        let mut budget = scx_num::budget::Budget::unlimited();
        let sharp: Vec<EdgeId> = all
            .iter()
            .copied()
            .filter(|&edge| {
                scx_blend::edge_faces_along(brep.inner(), edge, Vec3::Z, &mut budget, &stop).is_ok()
            })
            .collect();
        if sharp.is_empty() { Ok(all) } else { Ok(sharp) }
    }

    fn resolve_edge_ids(&self, handle: BodyHandle, edges: &[usize]) -> Result<Vec<EdgeId>, String> {
        let brep = self.body(handle)?.brep();
        crate::topo::select_edges_by_ordinals(brep, edges)
    }

    fn blend_edges(
        &mut self,
        handle: BodyHandle,
        edge_ids: Vec<EdgeId>,
        kind: BlendKind,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        if edge_ids.is_empty() {
            return Err("no edges selected".into());
        }
        let (ask, face_kind) = match kind {
            BlendKind::Fillet(radius) => {
                validate_positive("fillet radius", &[radius])?;
                (
                    BlendAsk {
                        edges: edge_ids,
                        size: Size::Radius(Length::from_mm(radius)),
                        section: Section::Circle,
                    },
                    BlendFaceKind::Round,
                )
            }
            BlendKind::Chamfer(distance) => {
                validate_positive("chamfer distance", &[distance])?;
                (
                    BlendAsk {
                        edges: edge_ids,
                        size: Size::Chamfer(Chamfer::Equal(Length::from_mm(distance))),
                        section: Section::Chord,
                    },
                    BlendFaceKind::Chamfer,
                )
            }
        };
        let source = self.body(handle)?.clone();
        source.prove().map_err(|error| error.to_string())?;
        let brep = source.brep();
        let opts = BlendOptions::default();
        let blended = self
            .kernel
            .as_mut()
            .with_cx(|cx| scx_blend::blend_with(brep.inner(), &[ask], &opts, cx))
            .map_err(|error| map_scx_error(OpKind::Blend, error.kind(), &error).to_string())?;

        for warning in &blended.done.report.warnings {
            match warning.kind {
                WarningKind::FeatureRemoved { how: Removal::Rounded } => {
                    self.warnings.push("a feature was taken whole by a larger round".to_owned());
                }
                WarningKind::FeatureRemoved { .. } => {
                    self.warnings
                        .push("a feature thinner than the resolution was left out".to_owned());
                }
                _ => {}
            }
        }

        let mut marks: Vec<(FaceId, BlendFaceKind)> =
            blended.made.iter().map(|face| (face.face(), face_kind)).collect();
        for fill in blended.fills() {
            for &face in fill.faces() {
                marks.push((face, BlendFaceKind::Corner));
            }
        }
        let carried = brep.carry_changes(blended.done.body, &blended.done.changes, &[]);
        let result_brep = carried.with_added_blend_marks(marks);
        Ok(self.push_body(SolidBody::new(result_brep)))
    }

    /// Fillet every edge on `handle` with circular `radius` in mm.
    pub fn fillet_all(&mut self, handle: BodyHandle, radius: f64) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        let edges = self.all_edge_ids(handle)?;
        self.blend_edges(handle, edges, BlendKind::Fillet(radius))
    }

    /// Fillet the specified 0-based `edges` on `handle` with circular `radius` in mm.
    pub fn fillet_edges(
        &mut self,
        handle: BodyHandle,
        edges: &[usize],
        radius: f64,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        let edge_ids = self.resolve_edge_ids(handle, edges)?;
        self.blend_edges(handle, edge_ids, BlendKind::Fillet(radius))
    }

    /// Chamfer every edge on `handle` with equal setback `distance` in mm.
    pub fn chamfer_all(&mut self, handle: BodyHandle, distance: f64) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        let edges = self.all_edge_ids(handle)?;
        self.blend_edges(handle, edges, BlendKind::Chamfer(distance))
    }

    /// Chamfer the specified 0-based `edges` on `handle` with equal setback `distance` in mm.
    pub fn chamfer_edges(
        &mut self,
        handle: BodyHandle,
        edges: &[usize],
        distance: f64,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        let edge_ids = self.resolve_edge_ids(handle, edges)?;
        self.blend_edges(handle, edge_ids, BlendKind::Chamfer(distance))
    }

    /// Hollow a solid body inward by `thickness` (mm, positive), removing `open_faces` (0-based indices).
    pub fn shell(
        &mut self,
        handle: BodyHandle,
        thickness: f64,
        open_faces: &[usize],
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        validate_positive("shell thickness", &[thickness])?;
        let source = self.body(handle)?.clone();
        let all_faces: Vec<FaceId> = source.brep().faces().map(|face| face.id()).collect();
        let mut seen = BTreeSet::new();
        let mut openings = Vec::with_capacity(open_faces.len());
        for &index in open_faces {
            let face_id = *all_faces.get(index).ok_or_else(|| {
                format!("face index {index} is out of bounds (body has {} faces)", all_faces.len())
            })?;
            if seen.insert(face_id) {
                openings.push(face_id);
            }
        }
        if !all_faces.is_empty() && openings.len() == all_faces.len() {
            return Err(
                "cannot remove every face in shell; keep at least one face to make a wall".into()
            );
        }
        let brep = crate::scx_ops::shell_body(self.kernel.as_mut(), &source, &openings, -thickness)
            .map_err(|error| error.to_string())?;
        Ok(self.push_body(SolidBody::new(brep)))
    }

    /// Fit each `M x N` 3D point grid to an exact tensor-product NURBS (or planar) sheet
    /// and stitch all sheets into a closed solid B-rep.
    pub fn sew_point_grids(&mut self, grids: &[Vec<Vec<[f64; 3]>>]) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        if grids.is_empty() {
            return Err("sew requires at least one surface point grid".into());
        }
        let mut sheets = Vec::with_capacity(grids.len());
        for (idx, grid) in grids.iter().enumerate() {
            let surface = fit_nurbs_surface_from_grid(grid)
                .map_err(|e| format!("sew surface[{idx}]: {e}"))?;
            let made = self
                .kernel
                .as_mut()
                .with_cx(|cx| scx_make::nurbs_sheet_on_plane(surface, None, cx))
                .map_err(|e| format!("sew sheet[{idx}]: {e}"))?;
            sheets.push(made.body);
        }
        let refs: Vec<&scx_brep::Brep> = sheets.iter().collect();
        let stitched = self
            .kernel
            .as_mut()
            .with_cx(|cx| scx_stitch::stitch(&refs, scx_stitch::Want::Solid, cx))
            .map_err(|e| format!("sew stitch: {e}"))?;
        let body = SolidBody::new(nodecraft_solidcore::Brep::new(stitched.done.body));
        body.prove().map_err(|e| format!("sew solid validation: {e}"))?;
        Ok(self.push_body(body))
    }

    /// Fit a single `M x N` 3D point grid into a sheet and thicken it into a solid (for `skin`).
    pub fn skin_point_grid(
        &mut self,
        grid: &[Vec<[f64; 3]>],
        thick: f64,
    ) -> Result<BodyHandle, String> {
        self.check_cancelled()?;
        let surface = fit_nurbs_surface_from_grid(grid).map_err(|e| format!("skin: {e}"))?;
        let made = self
            .kernel
            .as_mut()
            .with_cx(|cx| scx_make::nurbs_sheet_on_plane(surface, None, cx))
            .map_err(|e| format!("skin sheet: {e}"))?;
        let sheet_brep = nodecraft_solidcore::Brep::new(made.body);
        if thick.abs() <= 1e-6 {
            return Ok(self.push_body(SolidBody::new(sheet_brep)));
        }
        let how = if thick > 0.0 {
            scx_offset::Thicken::Out(scx_num::units::Length::from_mm(thick))
        } else {
            scx_offset::Thicken::In(scx_num::units::Length::from_mm(-thick))
        };
        let thickened = self
            .kernel
            .as_mut()
            .with_cx(|cx| {
                scx_offset::thicken(sheet_brep.inner(), how, scx_offset::Join::Extend, cx)
            })
            .map_err(|e| format!("skin thicken: {e}"))?;
        Ok(self.push_body(SolidBody::new(nodecraft_solidcore::Brep::new(thickened.body))))
    }

    // -------------------------------------------------------------------------
    // Queries
    // -------------------------------------------------------------------------

    /// Exact volume of `handle` in mm^3.
    pub fn volume(&mut self, handle: BodyHandle) -> Result<f64, String> {
        self.check_cancelled()?;
        self.body(handle)?.volume().map_err(|error| error.to_string())
    }

    /// Axis-aligned bounding box `[min_x, min_y, min_z, max_x, max_y, max_z]` in mm.
    pub fn bounds(&self, handle: BodyHandle) -> Result<[f64; 6], String> {
        let (min, max) = self.body(handle)?.bounds().map_err(|error| error.to_string())?;
        Ok([min[0], min[1], min[2], max[0], max[1], max[2]])
    }

    /// Number of faces on `handle`.
    pub fn face_count(&self, handle: BodyHandle) -> Result<usize, String> {
        Ok(self.body(handle)?.brep().faces().len())
    }

    /// Number of edges on `handle`.
    pub fn edge_count(&self, handle: BodyHandle) -> Result<usize, String> {
        Ok(self.body(handle)?.brep().edges().len())
    }

    /// Prove orientation/closedness and run `scx_check` geometry validation on `handle`.
    pub fn check(&mut self, handle: BodyHandle) -> Result<bool, String> {
        self.check_cancelled()?;
        let body = self.body(handle)?.clone();
        match self.kernel.as_mut().check_body(&body, CheckLevel::Geometry) {
            Ok(report) => Ok(report.is_valid()),
            Err(SessionError::Cancelled) => Err("cancelled".to_owned()),
            Err(SessionError::Invalid(_)) => Ok(false),
            Err(SessionError::Kernel(msg)) => Err(msg),
        }
    }

    /// Uniformly sample `count` (clamped to `0..=5000`) area-weighted points and unit outward
    /// surface normals on `handle` using deterministic `seed`.
    pub fn sample_surface(
        &mut self,
        handle: BodyHandle,
        count: usize,
        seed: u64,
    ) -> Result<Vec<SurfaceSample>, String> {
        self.sample_surface_spaced(handle, count, seed, 0.0)
    }

    /// Uniformly sample up to `count` (clamped to `0..=5000`) area-weighted points and unit outward
    /// surface normals on `handle` using deterministic `seed`, enforcing at least `min_spacing` mm
    /// Euclidean distance between accepted samples when `min_spacing > 0.0`.
    pub fn sample_surface_spaced(
        &mut self,
        handle: BodyHandle,
        count: usize,
        seed: u64,
        min_spacing: f64,
    ) -> Result<Vec<SurfaceSample>, String> {
        self.check_cancelled()?;
        if !min_spacing.is_finite() || min_spacing < 0.0 {
            return Err("sample_surface min_spacing must be finite and >= 0".into());
        }
        let body = self.body(handle)?;
        let count = count.min(5000);
        if count == 0 {
            return Ok(Vec::new());
        }

        let brep = body.brep().inner();

        struct FaceSampler<'b> {
            face: Face<'b>,
            outward_sign: f64,
            proved: bool,
            sides: CellSides<'b>,
            jets: SurfaceJets<'b, 1>,
        }

        struct UvCell {
            face_idx: usize,
            u0: f64,
            u1: f64,
            v0: f64,
            v1: f64,
            j_max: f64,
            fully_inside: bool,
        }

        const GRID: usize = 12;
        const PROBE_OFFSETS: [(f64, f64); 5] =
            [(0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];
        const APPROACH: [Approach; 2] = [Approach::Above; 2];

        let mut face_samplers: Vec<FaceSampler<'_>> = Vec::new();
        let mut cells: Vec<UvCell> = Vec::new();
        let mut cdf: Vec<f64> = Vec::new();
        let mut total_area = 0.0_f64;

        for (face_ordinal, face) in brep.faces().enumerate() {
            if face_ordinal & 15 == 0 {
                self.check_cancelled()?;
            }
            let front_solid = face.shell(FaceSide::Front).region().is_solid();
            let back_solid = face.shell(FaceSide::Back).region().is_solid();
            if front_solid && back_solid {
                // Skip internal partition faces shared between two solid regions.
                continue;
            }
            let outward_sign = if front_solid && !back_solid { -1.0 } else { 1.0 };
            let Some(uv_box) =
                face.uv_extent().or_else(|| face.uv_enclosure()).or_else(|| face.uv_box())
            else {
                continue;
            };
            let u_ivl = uv_box.x_interval();
            let v_ivl = uv_box.y_interval();
            let u_lo = u_ivl.min();
            let u_hi = u_ivl.max();
            let v_lo = v_ivl.min();
            let v_hi = v_ivl.max();
            let u_span = u_hi - u_lo;
            let v_span = v_hi - v_lo;
            if !(u_lo.is_finite()
                && u_hi.is_finite()
                && v_lo.is_finite()
                && v_hi.is_finite()
                && u_span > 1.0e-12
                && v_span > 1.0e-12)
            {
                continue;
            }

            let has_loops = face.loops().len() > 0;
            let proved = has_loops && face.is_region_proved();
            let mut sides = face.cell_sides();
            let mut jets = face.surface().jets::<1>();
            let face_idx = face_samplers.len();
            let mut face_added_cell = false;

            for iu in 0..GRID {
                let u0 = u_lo + (iu as f64 / GRID as f64) * u_span;
                let u1 = u_lo + ((iu + 1) as f64 / GRID as f64) * u_span;
                let du = u1 - u0;
                for iv in 0..GRID {
                    let v0 = v_lo + (iv as f64 / GRID as f64) * v_span;
                    let v1 = v_lo + ((iv + 1) as f64 / GRID as f64) * v_span;
                    let dv = v1 - v0;

                    let cell_side = if proved {
                        if let (Some(xu), Some(yv)) = (Extent1d::new(u0, u1), Extent1d::new(v0, v1))
                        {
                            sides.side_of(Extent2d::from_intervals(xu, yv))
                        } else {
                            None
                        }
                    } else {
                        Some(UvSide::Inside)
                    };
                    if cell_side == Some(UvSide::Outside) {
                        continue;
                    }
                    let fully_inside = !proved || cell_side == Some(UvSide::Inside);

                    let mut inside_hits = 0usize;
                    let mut j_sum = 0.0_f64;
                    let mut j_count = 0usize;
                    let mut j_max = 0.0_f64;
                    for &(fu, fv) in &PROBE_OFFSETS {
                        let uv = Point2::new(u0 + fu * du, v0 + fv * dv);
                        let is_in = if fully_inside {
                            true
                        } else {
                            sides.side_of_point(uv) != Some(UvSide::Outside)
                        };
                        if is_in {
                            inside_hits += 1;
                            let jet = jets.jet(uv, APPROACH);
                            if let (Some(su), Some(sv)) = (jet.get(1, 0), jet.get(0, 1)) {
                                let j = su.cross(sv).length();
                                if j.is_finite() && j > 0.0 {
                                    j_sum += j;
                                    j_count += 1;
                                    if j > j_max {
                                        j_max = j;
                                    }
                                }
                            }
                        }
                    }
                    if inside_hits == 0 || j_count == 0 || j_max <= 1.0e-12 {
                        continue;
                    }
                    let inside_frac = inside_hits as f64 / PROBE_OFFSETS.len() as f64;
                    let mean_j = j_sum / j_count as f64;
                    let cell_area = du * dv * mean_j * inside_frac;
                    if !cell_area.is_finite() || cell_area <= 1.0e-12 {
                        continue;
                    }
                    total_area += cell_area;
                    cells.push(UvCell {
                        face_idx,
                        u0,
                        u1,
                        v0,
                        v1,
                        j_max: j_max * 1.15,
                        fully_inside,
                    });
                    cdf.push(total_area);
                    face_added_cell = true;
                }
            }

            if face_added_cell {
                face_samplers.push(FaceSampler { face, outward_sign, proved, sides, jets });
            }
        }

        if cells.is_empty() || total_area <= 0.0 {
            return Err("body has no analytical surface area to sample".into());
        }

        let mut rng = crate::ScatterRng::new(seed);
        let mut samples: Vec<SurfaceSample> = Vec::with_capacity(count);
        let spaced = min_spacing > 0.0;
        let min_dist_sq = min_spacing * min_spacing;
        let inv_cell = if spaced { 1.0 / min_spacing } else { 0.0 };
        let max_attempts = if spaced {
            count.saturating_mul(64).max(4000)
        } else {
            count.saturating_mul(24).max(2000)
        };
        let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();

        for attempt in 0..max_attempts {
            if samples.len() >= count {
                break;
            }
            if attempt & 255 == 0 {
                self.check_cancelled()?;
            }
            let target = rng.unit() * total_area;
            let slot = cdf.partition_point(|&cum| cum <= target).min(cdf.len() - 1);
            let cell = &cells[slot];
            let u = cell.u0 + rng.unit() * (cell.u1 - cell.u0);
            let v = cell.v0 + rng.unit() * (cell.v1 - cell.v0);
            let uv = Point2::new(u, v);

            let sampler = &mut face_samplers[cell.face_idx];
            if !cell.fully_inside && sampler.proved {
                if sampler.sides.side_of_point(uv) != Some(UvSide::Inside) {
                    continue;
                }
            }

            let jet = sampler.jets.jet(uv, APPROACH);
            let (Some(su), Some(sv)) = (jet.get(1, 0), jet.get(0, 1)) else {
                continue;
            };
            let cross = su.cross(sv);
            let jacobian = cross.length();
            if !jacobian.is_finite() || jacobian <= 1.0e-12 {
                continue;
            }
            if rng.unit() * cell.j_max > jacobian {
                continue;
            }

            let pt = sampler.face.surface().point(uv);
            if !(pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite()) {
                continue;
            }
            let point = [pt.x, pt.y, pt.z];

            if spaced {
                let grid_cell = (
                    (point[0] * inv_cell).floor() as i64,
                    (point[1] * inv_cell).floor() as i64,
                    (point[2] * inv_cell).floor() as i64,
                );
                let mut too_close = false;
                'neighbors: for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(indices) =
                                grid.get(&(grid_cell.0 + dx, grid_cell.1 + dy, grid_cell.2 + dz))
                            {
                                for &idx in indices {
                                    let q = samples[idx].point;
                                    let ddx = point[0] - q[0];
                                    let ddy = point[1] - q[1];
                                    let ddz = point[2] - q[2];
                                    if ddx * ddx + ddy * ddy + ddz * ddz < min_dist_sq {
                                        too_close = true;
                                        break 'neighbors;
                                    }
                                }
                            }
                        }
                    }
                }
                if too_close {
                    continue;
                }
                grid.entry(grid_cell).or_default().push(samples.len());
            }

            let normal_vec = if let Some(unit) = sampler.face.surface().normal(uv, APPROACH) {
                let n = unit.as_vec();
                Vec3::new(
                    n.x * sampler.outward_sign,
                    n.y * sampler.outward_sign,
                    n.z * sampler.outward_sign,
                )
            } else if let Some(unit) = normalize_vec3(cross) {
                Vec3::new(
                    unit.x * sampler.outward_sign,
                    unit.y * sampler.outward_sign,
                    unit.z * sampler.outward_sign,
                )
            } else {
                continue;
            };

            samples
                .push(SurfaceSample { point, normal: [normal_vec.x, normal_vec.y, normal_vec.z] });
        }

        Ok(samples)
    }
}

fn normalize_vec3(v: Vec3) -> Option<Vec3> {
    let len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    if len_sq.is_finite() && len_sq > 1.0e-24 {
        let inv = 1.0 / len_sq.sqrt();
        Some(Vec3::new(v.x * inv, v.y * inv, v.z * inv))
    } else {
        None
    }
}

fn validate_finite(label: &str, values: &[f64]) -> Result<(), String> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!("{label} must be finite"));
    }
    Ok(())
}

fn validate_positive(label: &str, values: &[f64]) -> Result<(), String> {
    validate_finite(label, values)?;
    if values.iter().any(|value| *value <= 0.0) {
        return Err(format!("{label} must be positive"));
    }
    Ok(())
}

fn frame_at(cx: f64, cy: f64, cz: f64) -> Result<Frame, String> {
    validate_finite("frame origin", &[cx, cy, cz])?;
    Frame::new(Point3::new(cx, cy, cz), Vec3::Z, Vec3::X)
        .ok_or_else(|| "invalid coordinate frame".to_owned())
}

/// Fit an `M x N` 3D point grid into an exact interpolating tensor-product B-spline surface
/// using uniform parameters so surfaces sharing a boundary row/column match bit-for-bit.
fn fit_nurbs_surface_from_grid(
    grid: &[Vec<[f64; 3]>],
) -> Result<scx_nurbs_surface::NurbsSurface<3>, String> {
    let rows = grid.len();
    if rows < 2 {
        return Err("surface grid requires at least 2 rows".into());
    }
    let cols = grid[0].len();
    if cols < 2 {
        return Err("surface grid requires at least 2 columns".into());
    }
    for (r, row) in grid.iter().enumerate() {
        if row.len() != cols {
            return Err(format!("surface grid row {r} has {} points, expected {cols}", row.len()));
        }
    }
    let deg_u = (rows - 1).min(3);
    let deg_v = (cols - 1).min(3);
    let u_params: Vec<f64> = (0..rows).map(|i| i as f64 / (rows - 1) as f64).collect();
    let v_params: Vec<f64> = (0..cols).map(|j| j as f64 / (cols - 1) as f64).collect();
    let end = scx_nurbs::fit::End::Point;

    // Pass 1: interpolate every row along v.
    let mut knots_v = None;
    let mut q_rows: Vec<Vec<[f64; 3]>> = Vec::with_capacity(rows);
    for row in grid {
        let sp = scx_nurbs::fit::interpolate(row, &v_params, deg_v, &end, &end)
            .map_err(|e| format!("v-interpolation failed: {e}"))?;
        let curve = sp.into_curve().map_err(|e| format!("v-curve failed: {e}"))?;
        if knots_v.is_none() {
            knots_v = Some(
                scx_nurbs::KnotVector::new(deg_v, curve.knots().to_vec())
                    .map_err(|e| format!("v-knots failed: {e}"))?,
            );
        }
        q_rows.push(curve.points().to_vec());
    }
    let knots_v = knots_v.ok_or("empty v knot vector")?;

    // Pass 2: interpolate every column of Q along u.
    let mut knots_u = None;
    let mut ctrl = vec![[0.0_f64; 3]; rows * cols];
    for c in 0..cols {
        let col_data: Vec<[f64; 3]> = (0..rows).map(|r| q_rows[r][c]).collect();
        let sp = scx_nurbs::fit::interpolate(&col_data, &u_params, deg_u, &end, &end)
            .map_err(|e| format!("u-interpolation failed: {e}"))?;
        let curve = sp.into_curve().map_err(|e| format!("u-curve failed: {e}"))?;
        if knots_u.is_none() {
            knots_u = Some(
                scx_nurbs::KnotVector::new(deg_u, curve.knots().to_vec())
                    .map_err(|e| format!("u-knots failed: {e}"))?,
            );
        }
        for (r, &pt) in curve.points().iter().enumerate() {
            ctrl[r * cols + c] = pt;
        }
    }
    let knots_u = knots_u.ok_or("empty u knot vector")?;

    let net = scx_nurbs_surface::Net::new(rows, cols, ctrl)
        .map_err(|e| format!("control net failed: {e}"))?;
    scx_nurbs_surface::NurbsSurface::new(knots_u, knots_v, net, None)
        .map_err(|e| format!("NurbsSurface::new failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_solidcore::cancel::{Token, within};

    #[test]
    fn inputs_clone_and_outputs_round_trip() {
        let mut kernel = Kernel::new();
        let seed_box = SolidBody::new(crate::scx_test_box([-5.0, -5.0, -5.0], [10.0, 10.0, 10.0]));
        let mut host = ScxHost::new(&mut kernel, vec![seed_box]);

        assert_eq!(host.input_count(), 1);
        assert_eq!(host.body_count(), 1);
        assert!(host.has_input("shape"));
        assert!(!host.has_input("other"));
        let h0 = host.input_body(0).expect("input 0");
        assert_eq!(host.input_by_name("shape").expect("shape input"), h0);
        assert_eq!(host.inputs_by_name("shape"), vec![h0]);
        assert!(host.inputs_by_name("other").is_empty());
        assert!(host.input_body(1).is_err());
        let err = host.input_by_name("other").expect_err("missing port");
        assert_eq!(err, "script input port 'other' has no connected body");

        let h1 = host.clone_body(h0).expect("clone body");
        assert_eq!(host.body_count(), 2);
        assert_ne!(h0, h1);

        let outputs = host.take_outputs(&[h0, h1]).expect("take outputs");
        assert_eq!(outputs.len(), 2);
        assert!(host.take_outputs(&[99]).is_err());
        assert!(host.take_warnings().is_empty());
    }

    #[test]
    fn box_subtract_cylinder_volume_matches_analytical_expectation() {
        let mut kernel = Kernel::new();
        let mut host = ScxHost::new(&mut kernel, Vec::new());

        let box_h = host.make_box(20.0, 20.0, 20.0).expect("make_box");
        let cyl_h = host.make_cylinder(4.0, 30.0).expect("make_cylinder");
        let result_h = host.subtract(box_h, cyl_h).expect("subtract");

        let vol = host.volume(result_h).expect("volume");
        let expected = 8000.0 - std::f64::consts::PI * 4.0 * 4.0 * 20.0;
        assert!(
            (vol - expected).abs() < 1.0,
            "box - cylinder volume {vol} vs analytical {expected}"
        );
        assert!(host.check(result_h).expect("check"));
    }

    #[test]
    fn booleans_and_primitives_produce_expected_volumes() {
        let mut kernel = Kernel::new();
        let mut host = ScxHost::new(&mut kernel, Vec::new());

        let a = host.make_box_at(0.0, 0.0, 0.0, 10.0, 10.0, 10.0).expect("box a");
        let b = host.make_box_at(5.0, 0.0, 0.0, 10.0, 10.0, 10.0).expect("box b");
        let c = host.make_box_at(10.0, 0.0, 0.0, 10.0, 10.0, 10.0).expect("box c");

        let u = host.union(a, b).expect("union");
        assert!((host.volume(u).expect("union vol") - 1500.0).abs() < 1.0);

        let i = host.intersect(a, b).expect("intersect");
        assert!((host.volume(i).expect("intersect vol") - 500.0).abs() < 1.0);

        let all = host.union_all(&[a, b, c]).expect("union_all");
        assert!((host.volume(all).expect("union_all vol") - 2000.0).abs() < 1.0);

        let s = host.make_sphere_at(1.0, 2.0, 3.0, 5.0).expect("sphere_at");
        let expected_sphere = (4.0 / 3.0) * std::f64::consts::PI * 125.0;
        assert!((host.volume(s).expect("sphere vol") - expected_sphere).abs() < 1.0);
        let sb = host.bounds(s).expect("sphere bounds");
        for (got, want) in sb.iter().zip([-4.0, -3.0, -2.0, 6.0, 7.0, 8.0]) {
            assert!((got - want).abs() < 1.0e-3, "sphere bounds {sb:?}");
        }

        let cone = host.make_cone(6.0, 0.0, 10.0).expect("cone");
        let expected_cone = std::f64::consts::PI * 36.0 * 10.0 / 3.0;
        assert!((host.volume(cone).expect("cone vol") - expected_cone).abs() < 1.0);

        let torus = host.make_torus(10.0, 2.0).expect("torus");
        let expected_torus = 2.0 * std::f64::consts::PI * std::f64::consts::PI * 10.0 * 4.0;
        assert!((host.volume(torus).expect("torus vol") - expected_torus).abs() < 2.0);
    }

    #[test]
    fn translate_rotate_scale_mirror_and_extrude_polygon() {
        let mut kernel = Kernel::new();
        let mut host = ScxHost::new(&mut kernel, Vec::new());

        // Extrude a 10 x 6 rectangle from z=0..5 (both CW and CCW accepted).
        let rect_cw = [[0.0, 0.0], [0.0, 6.0], [10.0, 6.0], [10.0, 0.0]];
        let poly = host.extrude_polygon(&rect_cw, 5.0).expect("extrude_polygon");
        assert!((host.volume(poly).expect("poly vol") - 300.0).abs() < 1.0e-3);
        let b = host.bounds(poly).expect("poly bounds");
        for (got, want) in b.iter().zip([0.0, 0.0, 0.0, 10.0, 6.0, 5.0]) {
            assert!((got - want).abs() < 1.0e-3, "poly bounds {b:?}");
        }

        // Translate by (10, -3, 2).
        let moved = host.translate(poly, 10.0, -3.0, 2.0).expect("translate");
        let mb = host.bounds(moved).expect("moved bounds");
        for (got, want) in mb.iter().zip([10.0, -3.0, 2.0, 20.0, 3.0, 7.0]) {
            assert!((got - want).abs() < 1.0e-3, "moved bounds {mb:?}");
        }

        // Rotate a 20 x 10 x 4 centered box by 90 deg about Z -> 10 x 20 x 4.
        let rect_box = host.make_box(20.0, 10.0, 4.0).expect("rect box");
        let rotated = host.rotate_deg(rect_box, 0.0, 0.0, 90.0).expect("rotate_deg");
        let rb = host.bounds(rotated).expect("rotated bounds");
        for (got, want) in rb.iter().zip([-5.0, -10.0, -2.0, 5.0, 10.0, 2.0]) {
            assert!((got - want).abs() < 1.0e-3, "rotated bounds {rb:?}");
        }

        // Scale by 2 -> 8x volume.
        let scaled = host.scale(rect_box, 2.0).expect("scale");
        assert!((host.volume(scaled).expect("scaled vol") - 800.0 * 8.0).abs() < 1.0);

        // Mirror moved polygon across YZ plane (normal X) -> X becomes [-20, -10].
        let mirrored = host.mirror(moved, 1.0, 0.0, 0.0).expect("mirror");
        let mirb = host.bounds(mirrored).expect("mirrored bounds");
        for (got, want) in mirb.iter().zip([-20.0, -3.0, 2.0, -10.0, 3.0, 7.0]) {
            assert!((got - want).abs() < 1.0e-3, "mirrored bounds {mirb:?}");
        }
        assert!(host.check(mirrored).expect("mirrored valid"));
    }

    #[test]
    fn fillet_chamfer_and_shell() {
        let mut kernel = Kernel::new();
        let mut host = ScxHost::new(&mut kernel, Vec::new());

        let box_h = host.make_box(20.0, 20.0, 20.0).expect("box");
        let box_vol = host.volume(box_h).expect("box vol");

        let filleted_all = host.fillet_all(box_h, 2.0).expect("fillet_all");
        let fa_vol = host.volume(filleted_all).expect("fillet_all vol");
        assert!(fa_vol > 0.0 && fa_vol < box_vol - 10.0, "fillet_all vol {fa_vol}");
        assert!(host.face_count(filleted_all).expect("faces") > 6);
        assert!(host.check(filleted_all).expect("fillet_all check"));

        let filleted_one = host.fillet_edges(box_h, &[0], 2.0).expect("fillet_edges");
        let f1_vol = host.volume(filleted_one).expect("fillet_edges vol");
        assert!(f1_vol > fa_vol && f1_vol < box_vol, "fillet_edges vol {f1_vol}");

        let chamfered_all = host.chamfer_all(box_h, 2.0).expect("chamfer_all");
        let ca_vol = host.volume(chamfered_all).expect("chamfer_all vol");
        assert!(ca_vol > 0.0 && ca_vol < box_vol - 10.0, "chamfer_all vol {ca_vol}");
        assert!(host.face_count(chamfered_all).expect("faces") > 6);
        assert!(host.check(chamfered_all).expect("chamfer_all check"));

        let chamfered_one = host.chamfer_edges(box_h, &[0], 2.0).expect("chamfer_edges");
        let c1_vol = host.volume(chamfered_one).expect("chamfer_edges vol");
        assert!(c1_vol > ca_vol && c1_vol < box_vol, "chamfer_edges vol {c1_vol}");

        let closed_shell = host.shell(box_h, 1.0, &[]).expect("closed shell");
        let closed_vol = host.volume(closed_shell).expect("closed shell vol");
        assert!((closed_vol - 2168.0).abs() < 1.0, "closed shell vol {closed_vol}");
        assert!(host.check(closed_shell).expect("closed shell check"));

        let open_shell = host.shell(box_h, 1.0, &[0]).expect("open shell");
        let open_vol = host.volume(open_shell).expect("open shell vol");
        assert!(open_vol > 0.0 && open_vol < closed_vol, "open shell vol {open_vol}");
        assert!(host.check(open_shell).expect("open shell check"));
    }

    #[test]
    fn queries_report_counts_bounds_and_invalid_body_check() {
        let mut kernel = Kernel::new();
        let bad =
            SolidBody::new(crate::scx_test_inside_out_box([-5.0, -5.0, -5.0], [10.0, 10.0, 10.0]));
        let mut host = ScxHost::new(&mut kernel, vec![bad]);

        let bad_h = host.input_body(0).expect("bad input");
        assert!(!host.check(bad_h).expect("check returns Ok(false) on inside-out box"));

        let box_h = host.make_box(40.0, 30.0, 20.0).expect("box");
        assert_eq!(host.face_count(box_h).expect("face_count"), 6);
        assert_eq!(host.edge_count(box_h).expect("edge_count"), 12);
        assert!((host.volume(box_h).expect("volume") - 24_000.0).abs() < 1.0);
        let bounds = host.bounds(box_h).expect("bounds");
        for (got, want) in bounds.iter().zip([-20.0, -15.0, -10.0, 20.0, 15.0, 10.0]) {
            assert!((got - want).abs() < 1.0e-3, "bounds {bounds:?}");
        }
        assert!(host.check(box_h).expect("check valid box"));
    }

    #[test]
    fn cancellation_token_stops_operation_cleanly() {
        let token = Token::new();
        token.cancel();
        let result = within(&token, || {
            let mut kernel = Kernel::new();
            let mut host = ScxHost::new(&mut kernel, Vec::new());
            host.make_box(10.0, 10.0, 10.0)
        });
        let err = result.expect_err("cancelled token should stop operation");
        assert!(err.contains("cancelled"), "unexpected error: {err}");
    }

    #[test]
    fn sample_surface_and_place_on_normal_align_to_sphere_normals() {
        let mut kernel = Kernel::new();
        let mut host = ScxHost::new(&mut kernel, Vec::new());

        let sphere = host.make_sphere(10.0).expect("make_sphere");
        assert!(host.sample_surface(sphere, 0, 1).expect("zero samples").is_empty());

        let samples_a = host.sample_surface(sphere, 24, 42).expect("sample_surface");
        let samples_b = host.sample_surface(sphere, 24, 42).expect("sample_surface deterministic");
        assert_eq!(samples_a.len(), 24);
        assert_eq!(samples_a, samples_b);

        let pin = host.make_cylinder(0.6, 3.0).expect("make_cylinder");
        for sample in &samples_a {
            let [px, py, pz] = sample.point;
            let [nx, ny, nz] = sample.normal;
            let r = (px * px + py * py + pz * pz).sqrt();
            assert!((r - 10.0).abs() < 0.1, "expected point on r=10 sphere, got r={r}");

            let n_len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((n_len - 1.0).abs() < 1.0e-9, "expected unit normal, got {n_len}");

            let radial = [px / r, py / r, pz / r];
            let dot = nx * radial[0] + ny * radial[1] + nz * radial[2];
            assert!(dot > 0.995, "expected outward radial normal, dot={dot}");

            let placed =
                host.place_on_normal(pin, sample.point, sample.normal).expect("place_on_normal");
            assert!(host.check(placed).expect("placed cylinder check"));
            let b = host.bounds(placed).expect("placed bounds");
            let center = [(b[0] + b[3]) * 0.5, (b[1] + b[4]) * 0.5, (b[2] + b[5]) * 0.5];
            let dist =
                ((center[0] - px).powi(2) + (center[1] - py).powi(2) + (center[2] - pz).powi(2))
                    .sqrt();
            assert!(dist < 0.05, "expected placed cylinder centered near sample, dist={dist}");
        }

        // Degenerate +/-Z normals, +X alignment, and invalid zero normal.
        let pos_z = host.place_on_normal(pin, [1.0, 2.0, 3.0], [0.0, 0.0, 5.0]).expect("+Z");
        let neg_z = host.place_on_normal(pin, [1.0, 2.0, 3.0], [0.0, 0.0, -5.0]).expect("-Z");
        let pos_x = host.place_on_normal(pin, [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]).expect("+X");
        assert!(host.check(pos_z).expect("+Z valid"));
        assert!(host.check(neg_z).expect("-Z valid"));
        assert!(host.check(pos_x).expect("+X valid"));
        let b_pos = host.bounds(pos_z).expect("+Z bounds");
        let b_neg = host.bounds(neg_z).expect("-Z bounds");
        let b_x = host.bounds(pos_x).expect("+X bounds");
        for (got, want) in b_pos.iter().zip([0.4, 1.4, 1.5, 1.6, 2.6, 4.5]) {
            assert!((got - want).abs() < 1.0e-3, "+Z bounds {b_pos:?}");
        }
        for (got, want) in b_neg.iter().zip([0.4, 1.4, 1.5, 1.6, 2.6, 4.5]) {
            assert!((got - want).abs() < 1.0e-3, "-Z bounds {b_neg:?}");
        }
        for (got, want) in b_x.iter().zip([-1.5, -0.6, -0.6, 1.5, 0.6, 0.6]) {
            assert!((got - want).abs() < 1.0e-3, "+X bounds {b_x:?}");
        }
        assert!(host.place_on_normal(pin, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]).is_err());
    }

    #[test]
    fn named_inputs_register_bodies_in_order_and_by_port() {
        let mut kernel = Kernel::new();
        let target = SolidBody::new(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let item_a = SolidBody::new(crate::scx_test_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]));
        let item_b = SolidBody::new(crate::scx_test_box([0.0, 0.0, 0.0], [3.0, 3.0, 3.0]));
        let host = ScxHost::with_named_inputs(
            &mut kernel,
            vec![
                ("target".to_owned(), vec![target]),
                ("item".to_owned(), vec![item_a, item_b]),
                ("empty".to_owned(), Vec::new()),
            ],
        );

        assert_eq!(host.input_count(), 3);
        assert!(host.has_input("target"));
        assert!(host.has_input("item"));
        assert!(!host.has_input("empty"));
        assert!(!host.has_input("missing"));

        assert_eq!(host.input_by_name("target").expect("target"), 0);
        assert_eq!(host.input_by_name("item").expect("item"), 1);
        assert_eq!(host.inputs_by_name("target"), vec![0]);
        assert_eq!(host.inputs_by_name("item"), vec![1, 2]);
        assert!(host.inputs_by_name("empty").is_empty());
        assert_eq!(
            host.input_by_name("empty").expect_err("empty port"),
            "script input port 'empty' has no connected body"
        );
        assert_eq!(host.input_body(0).expect("flat 0"), 0);
        assert_eq!(host.input_body(1).expect("flat 1"), 1);
        assert_eq!(host.input_body(2).expect("flat 2"), 2);
    }

    #[test]
    fn subtract_all_cuts_multiple_tools_and_handles_empty_tools() {
        let mut kernel = Kernel::new();
        let mut host = ScxHost::new(&mut kernel, Vec::new());
        let plate = host.make_box(40.0, 20.0, 10.0).expect("plate");
        let hole_a = host.make_cylinder_at(-10.0, 0.0, 0.0, 3.0, 14.0).expect("hole a");
        let hole_b = host.make_cylinder_at(10.0, 0.0, 0.0, 3.0, 14.0).expect("hole b");

        let unchanged = host.subtract_all(plate, &[]).expect("empty tools");
        assert!((host.volume(unchanged).expect("vol") - 8000.0).abs() < 1.0);

        let cut = host.subtract_all(plate, &[hole_a, hole_b]).expect("subtract_all");
        assert!(host.check(cut).expect("cut valid"));
        let expected_vol = 8000.0 - 2.0 * std::f64::consts::PI * 9.0 * 10.0;
        let actual_vol = host.volume(cut).expect("cut vol");
        assert!(
            (actual_vol - expected_vol).abs() < 5.0,
            "expected ~{expected_vol:.2}, got {actual_vol:.2}"
        );
    }

    #[test]
    fn sample_surface_spaced_enforces_minimum_distance_and_determinism() {
        let mut kernel = Kernel::new();
        let mut host = ScxHost::new(&mut kernel, Vec::new());
        let sphere = host.make_sphere(12.0).expect("sphere");

        let min_spacing = 4.0;
        let a = host.sample_surface_spaced(sphere, 60, 42, min_spacing).expect("spaced a");
        let b = host.sample_surface_spaced(sphere, 60, 42, min_spacing).expect("spaced b");
        assert_eq!(a, b, "spaced sampling must be deterministic by seed");
        assert!(!a.is_empty());

        for i in 0..a.len() {
            for j in (i + 1)..a.len() {
                let dx = a[i].point[0] - a[j].point[0];
                let dy = a[i].point[1] - a[j].point[1];
                let dz = a[i].point[2] - a[j].point[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                assert!(
                    dist >= min_spacing - 1.0e-9,
                    "samples {i} and {j} too close: {dist} < {min_spacing}"
                );
            }
        }
        assert!(host.sample_surface_spaced(sphere, 10, 1, -1.0).is_err());

        // Analytical accuracy: every sphere sample lies on r = 12.0 to machine precision
        // (far tighter than any tessellation chord error) and points radially outward.
        for s in &a {
            let r = (s.point[0].powi(2) + s.point[1].powi(2) + s.point[2].powi(2)).sqrt();
            assert!((r - 12.0).abs() < 1.0e-10, "expected analytical radius 12.0, got {r}");
            let dot =
                (s.point[0] * s.normal[0] + s.point[1] * s.normal[1] + s.point[2] * s.normal[2])
                    / r;
            assert!(dot > 1.0 - 1.0e-10, "expected exact outward normal, got dot={dot}");
        }

        // Trimmed faces: a box with a centered Z through-hole must not yield samples inside the hole.
        let plate = host.make_box(30.0, 30.0, 10.0).expect("plate");
        let hole = host.make_cylinder(8.0, 14.0).expect("hole");
        let holed = host.subtract(plate, hole).expect("holed plate");
        let trimmed = host.sample_surface(holed, 200, 99).expect("trimmed samples");
        assert_eq!(trimmed.len(), 200);
        for s in &trimmed {
            if s.point[2].abs() > 4.9 {
                let radial = (s.point[0].powi(2) + s.point[1].powi(2)).sqrt();
                assert!(radial >= 7.99, "sample landed inside trimmed hole: {s:?}");
            }
        }
    }
}
