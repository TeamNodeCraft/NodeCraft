//! NodeCraft's shared `Brep` wrapper over `scx_brep::Brep`.
//!
//! `scx_brep::Brep` is an immutable, `Arc`-backed geometric/topological body.
//! Application-level face metadata (Look-node RGB colours and blend-face marks)
//! travels alongside the body in this single wrapper and propagates across every
//! `scx` operation via [`scx_brep::carry`].

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Deref;
use std::sync::Arc;

use scx_bodyq::{BodyqDefect, BodyqError, BodyqRefusal, face_interior, face_uv, tight_body_boxes};
use scx_brep::op::{Cx, NoTrace, Scratch, Settings};
use scx_brep::{Carry, Changes, Document, Face, FaceId, UvSide};
use scx_num::budget::{Budget, Stop};
use scx_num::frame::Frame;
use scx_num::units::{Accuracy, coincident};
use scx_num::vector3d::Point3;

/// What kind of blend created a face (used for UI highlighting and blend tracking).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendFaceKind {
    Round,
    Chamfer,
    Corner,
}

/// Immutable B-rep body with application face metadata (colours and blend marks).
///
/// Dereferences to [`scx_brep::Brep`] so geometry and topology readers can pass
/// `&Brep` directly to any `scx` function. Cloning is O(1).
#[derive(Clone, Debug)]
pub struct Brep {
    inner: scx_brep::Brep,
    face_colors: Arc<BTreeMap<FaceId, [f32; 3]>>,
    blend_marks: Arc<BTreeMap<FaceId, BlendFaceKind>>,
}

impl Deref for Brep {
    type Target = scx_brep::Brep;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl From<scx_brep::Brep> for Brep {
    fn from(inner: scx_brep::Brep) -> Self {
        Self::new(inner)
    }
}

/// Carry rule for face metadata: splits keep the attribute, merges keep the first.
struct KeepFirst;

impl<T: Clone> Carry<T> for KeepFirst {
    fn split(&self, from: &T) -> Option<T> {
        Some(from.clone())
    }

    fn merge(&self, values: &[&T]) -> Option<T> {
        values.first().map(|v| (*v).clone())
    }

    fn coincident(&self, onto: Option<&T>, from: &T) -> Option<T> {
        onto.cloned().or_else(|| Some(from.clone()))
    }

    fn offset(&self, from: &T) -> Option<T> {
        Some(from.clone())
    }
}

/// One kind of face metadata carried across `changes`: `operands[k]` is operand `k`'s, the
/// edited body's own first.
fn carry_faces<T: Clone>(
    changes: &Changes,
    operands: &[&BTreeMap<FaceId, T>],
) -> Arc<BTreeMap<FaceId, T>> {
    match operands.first() {
        Some(own) if operands.iter().any(|map| !map.is_empty()) => {
            Arc::new(scx_brep::carry(&changes.faces, own, operands, &KeepFirst))
        }
        _ => Arc::new(BTreeMap::new()),
    }
}

impl Brep {
    /// Wrap a freshly constructed `scx_brep::Brep` with empty face metadata.
    #[must_use]
    pub fn new(inner: scx_brep::Brep) -> Self {
        Self {
            inner,
            face_colors: Arc::new(BTreeMap::new()),
            blend_marks: Arc::new(BTreeMap::new()),
        }
    }

    /// The underlying `scx_brep::Brep`.
    #[must_use]
    pub fn inner(&self) -> &scx_brep::Brep {
        &self.inner
    }

    /// Unwrap into the underlying `scx_brep::Brep`.
    #[must_use]
    pub fn into_inner(self) -> scx_brep::Brep {
        self.inner
    }

    /// Replace the underlying geometry while keeping face metadata intact
    /// (valid for transforms that preserve face IDs).
    #[must_use]
    pub fn with_inner(&self, inner: scx_brep::Brep) -> Self {
        Self {
            inner,
            face_colors: Arc::clone(&self.face_colors),
            blend_marks: Arc::clone(&self.blend_marks),
        }
    }

    /// Per-face linear RGB colours set by Look nodes.
    #[must_use]
    pub fn face_colors(&self) -> &BTreeMap<FaceId, [f32; 3]> {
        &self.face_colors
    }

    /// Per-face blend marks set by fillet/chamfer operations.
    #[must_use]
    pub fn blend_marks(&self) -> &BTreeMap<FaceId, BlendFaceKind> {
        &self.blend_marks
    }

    /// Paint every live face of this body with one uniform linear RGB colour.
    #[must_use]
    pub fn with_uniform_color(&self, color: [f32; 3]) -> Self {
        let mut map = BTreeMap::new();
        for face in self.inner.faces() {
            map.insert(face.id(), color);
        }
        Self {
            inner: self.inner.clone(),
            face_colors: Arc::new(map),
            blend_marks: Arc::clone(&self.blend_marks),
        }
    }

    /// Return a copy with explicit face colours.
    #[must_use]
    pub fn with_face_colors(&self, colors: BTreeMap<FaceId, [f32; 3]>) -> Self {
        Self {
            inner: self.inner.clone(),
            face_colors: Arc::new(colors),
            blend_marks: Arc::clone(&self.blend_marks),
        }
    }

    /// Return a copy with additional blend marks merged in.
    #[must_use]
    pub fn with_added_blend_marks(
        &self,
        marks: impl IntoIterator<Item = (FaceId, BlendFaceKind)>,
    ) -> Self {
        let mut map = (*self.blend_marks).clone();
        for (face, kind) in marks {
            map.insert(face, kind);
        }
        Self {
            inner: self.inner.clone(),
            face_colors: Arc::clone(&self.face_colors),
            blend_marks: Arc::new(map),
        }
    }

    /// Carry face colours and blend marks from `self` and `tools` across `changes` onto
    /// `new_inner`.
    ///
    /// The kernel numbers the bodies of an operation from the one it edits: `self` is
    /// operand 0 and `tools[k]` is operand `k + 1`.
    #[must_use]
    pub fn carry_changes(
        &self,
        new_inner: scx_brep::Brep,
        changes: &Changes,
        tools: &[&Brep],
    ) -> Self {
        let bodies = || std::iter::once(self).chain(tools.iter().copied());
        Self {
            inner: new_inner,
            face_colors: carry_faces(changes, &bodies().map(Self::face_colors).collect::<Vec<_>>()),
            blend_marks: carry_faces(changes, &bodies().map(Self::blend_marks).collect::<Vec<_>>()),
        }
    }

    /// Give each of `faces` the colour and blend mark of the first of `sources` it came from
    /// that has one, where the face has none yet.
    ///
    /// [`Self::carry_changes`] is exact and is the one to use when the kernel says which
    /// body each face came from. `scx_boolean::boolean_all` over three or more bodies does
    /// not: it names the faces of bodies it made on the way. Here a face came from a
    /// source's face when it lies on that face's surface and the two overlap. The faces
    /// themselves are not touched, so saved picks (positions in the face order) still hold.
    ///
    /// # Errors
    ///
    /// Only when `cx` is cancelled or its budget runs out. A face whose surface the kernel
    /// cannot measure to stays without a colour or mark.
    pub fn with_metadata_from(
        mut self,
        faces: impl IntoIterator<Item = FaceId>,
        sources: &[&Brep],
        cx: &mut Cx<'_>,
    ) -> Result<Self, BodyqError> {
        let sources: Vec<_> = sources.iter().filter(|source| source.has_metadata()).collect();
        if sources.is_empty() {
            return Ok(self);
        }
        let (mut budget, stop) = (cx.budget(), cx.stop);
        let mut face_colors = (*self.face_colors).clone();
        let mut blend_marks = (*self.blend_marks).clone();
        for id in faces {
            let Some(face) = self.inner.face(id) else { continue };
            let Some(extent) = face.bounding_box() else { continue };
            let points = inner_points(face);
            let near = sources.iter().flat_map(|source| {
                source.inner.faces_meeting(extent).map(move |from| (*source, from))
            });
            for (source, from) in near {
                let color =
                    source.face_colors.get(&from.id()).filter(|_| !face_colors.contains_key(&id));
                let mark =
                    source.blend_marks.get(&from.id()).filter(|_| !blend_marks.contains_key(&id));
                if (color.is_none() && mark.is_none())
                    || !came_from(&self.inner, face, &points, source, from, &mut budget, stop)?
                {
                    continue;
                }
                face_colors.extend(color.map(|&color| (id, color)));
                blend_marks.extend(mark.map(|&mark| (id, mark)));
            }
        }
        self.face_colors = Arc::new(face_colors);
        self.blend_marks = Arc::new(blend_marks);
        Ok(self)
    }

    /// Give the faces that a feature added to `part`, or cut into it, the part's colour.
    ///
    /// `self` is the result, with the colours of `part` carried onto it. New faces that meet
    /// each other take one colour: that of the painted face they meet, the one with the lowest
    /// id if there are several. They stay unpainted where they meet no painted face. Faces that
    /// have a colour keep it, and unpainted faces of `part` stay unpainted.
    ///
    /// This is for a feature of one part. A Boolean of two bodies leaves each body's faces as
    /// they were.
    ///
    /// # Errors
    ///
    /// Only when `cx` is cancelled or its budget runs out.
    pub fn with_part_colour(mut self, part: &[&Brep], cx: &mut Cx<'_>) -> Result<Self, BodyqError> {
        if self.face_colors.is_empty() {
            return Ok(self);
        }
        let (mut budget, stop) = (cx.budget(), cx.stop);
        let mut new = BTreeSet::new();
        for face in self.inner.faces() {
            if !self.face_colors.contains_key(&face.id())
                && !self.was_unpainted(face, part, &mut budget, stop)?
            {
                new.insert(face.id());
            }
        }
        let mut face_colors = (*self.face_colors).clone();
        while let Some(first) = new.pop_first() {
            let (group, met) = self.group_of(first, &mut new);
            let color = met.iter().find_map(|face| self.face_colors.get(face));
            face_colors.extend(color.into_iter().flat_map(|&c| group.iter().map(move |&f| (f, c))));
        }
        self.face_colors = Arc::new(face_colors);
        Ok(self)
    }

    /// Whether `face` of this body is, or is a piece of, an unpainted face of `part`.
    fn was_unpainted(
        &self,
        face: Face<'_>,
        part: &[&Brep],
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<bool, BodyqError> {
        let Some(extent) = face.bounding_box() else { return Ok(false) };
        let points = inner_points(face);
        let unpainted = part.iter().flat_map(|body| {
            let faces = body.inner.faces_meeting(extent).map(move |from| (*body, from));
            faces.filter(|(body, from)| !body.face_colors.contains_key(&from.id()))
        });
        for (body, from) in unpainted {
            if came_from(&self.inner, face, &points, body, from, budget, stop)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The faces of `among` joined to `first` through each other, taken out of `among`, and the
    /// other faces they meet along an edge.
    fn group_of(
        &self,
        first: FaceId,
        among: &mut BTreeSet<FaceId>,
    ) -> (Vec<FaceId>, BTreeSet<FaceId>) {
        let mut group = vec![first];
        let mut met = BTreeSet::new();
        let mut next = 0;
        while let Some(&id) = group.get(next) {
            next += 1;
            let uses = self.inner.face(id).into_iter().flat_map(Face::uses);
            for beside in uses.flat_map(|used| used.edge().fins()).map(|fin| fin.face) {
                if among.remove(&beside) {
                    group.push(beside);
                } else {
                    met.insert(beside);
                }
            }
        }
        (group, met)
    }

    /// Whether any face has a colour or a blend mark.
    fn has_metadata(&self) -> bool {
        !self.face_colors.is_empty() || !self.blend_marks.is_empty()
    }

    /// Whether this body has at least one solid region.
    #[must_use]
    pub fn is_solid(&self) -> bool {
        is_manifold_solid(&self.inner)
    }

    /// Axis-aligned bounding box `([min_x, min_y, min_z], [max_x, max_y, max_z])`.
    #[must_use]
    pub fn bounds(&self) -> Option<([f64; 3], [f64; 3])> {
        let ext = self.inner.bounding_box()?;
        let lo = ext.min();
        let hi = ext.max();
        Some(([lo.x, lo.y, lo.z], [hi.x, hi.y, hi.z]))
    }

    /// The least and greatest height of the body above `frame`'s plane, along its z axis.
    ///
    /// [`Self::bounds`] holds the whole body, so it is grown by the kernel's tolerances, and it
    /// lies along the world axes. These are heights the body reaches: a flat end is read where
    /// it is.
    ///
    /// # Errors
    ///
    /// For an empty body, or when `cx` is cancelled or its budget runs out.
    pub fn reach_along(&self, frame: &Frame, cx: &mut Cx<'_>) -> Result<[f64; 2], BodyqError> {
        let moved = || BodyqError::Defect(BodyqDefect::Moved);
        let into = frame.to_affine().inverse().ok_or(BodyqError::Refused(BodyqRefusal::Seat))?;
        let mut draft = self.inner.edit();
        draft.transform(&into, cx.doc).map_err(|_| moved())?;
        let (body, _) = draft.finish(cx.doc).map_err(|_| moved())?;
        let reached = tight_body_boxes(&body, cx)?.inner;
        Ok([reached.z_min(), reached.z_max()])
    }
}

/// Points spread over the inside of `face`.
fn inner_points(face: Face<'_>) -> Vec<Point3> {
    face.record().inner_uvs().into_iter().map(|uv| face.surface().point(uv)).collect()
}

/// Whether `face` of `body` is a piece of `from`, a face of `source`, or was merged with it:
/// `points`, spread over the inside of `face`, all lie on `from`'s surface, and the two faces
/// overlap. Points in two directions tell one surface from two that only touch.
fn came_from(
    body: &scx_brep::Brep,
    face: Face<'_>,
    points: &[Point3],
    source: &scx_brep::Brep,
    from: Face<'_>,
    budget: &mut Budget,
    stop: &Stop,
) -> Result<bool, BodyqError> {
    let accuracy = |face: Face<'_>| face.accuracy().unwrap_or(Accuracy::ZERO);
    let same_place = coincident(body.resolution(), accuracy(face), accuracy(from)).mm();
    let mut overlap = false;
    for &point in points {
        match face_uv(source, from.id(), point, budget, stop) {
            Ok(foot) if foot.gap.mm() <= same_place => {
                overlap |= foot.side == Some(UvSide::Inside);
            }
            Err(error @ (BodyqError::Cancelled | BodyqError::Exhausted { .. })) => {
                return Err(error);
            }
            Ok(_) | Err(_) => return Ok(false),
        }
    }
    if points.is_empty() || overlap {
        return Ok(overlap);
    }
    // `from` may be a part of a merged face too small to hold one of its points.
    from.inner_point()
        .map_or(Ok(false), |point| face_interior(body, face.id(), point, budget, stop))
}

/// Whether `brep` contains at least one solid region with closed faces.
#[must_use]
pub fn is_manifold_solid(brep: &scx_brep::Brep) -> bool {
    brep.regions().any(|r| r.is_solid()) && brep.faces().len() > 0
}

thread_local! {
    static THREAD_SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}

/// Run `f` with a thread-local `scx` operation context (`Cx`) using the default
/// [`Document`], an unlimited [`Settings`] budget, and the current thread's
/// cancellation [`Stop`] handle.
pub fn with_cx<R>(f: impl FnOnce(&mut Cx<'_>) -> R) -> R {
    let stop = crate::session::cancel::current_stop();
    with_cx_stop(&stop, f)
}

/// Run `f` with a thread-local `scx` operation context and a caller-supplied [`Stop`] flag.
/// Falls back to a local [`Scratch`] on re-entrant calls so nested `with_cx` never panics.
pub fn with_cx_stop<R>(stop: &Stop, f: impl FnOnce(&mut Cx<'_>) -> R) -> R {
    let doc = nodecraft_kernel_profile::document();
    let settings = Settings::new();
    THREAD_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => {
            let mut cx = Cx::new(&doc, &settings, &mut scratch, stop, &NoTrace);
            f(&mut cx)
        }
        Err(_) => {
            let mut local = Scratch::new();
            let mut cx = Cx::new(&doc, &settings, &mut local, stop, &NoTrace);
            f(&mut cx)
        }
    })
}

/// Default `scx` [`Document`].
#[must_use]
pub fn default_document() -> Document {
    nodecraft_kernel_profile::document()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::cancel;

    #[test]
    fn with_cx_supports_reentrancy_and_uses_current_stop() {
        let token = cancel::Token::new();
        token.cancel();
        let (outer_stopped, inner_stopped) = cancel::within(&token, || {
            with_cx(|outer| {
                let outer_flag = outer.stop.is_set();
                let inner_flag = with_cx(|inner| inner.stop.is_set());
                (outer_flag, inner_flag)
            })
        });
        assert!(outer_stopped, "outer with_cx must observe current cancel token");
        assert!(inner_stopped, "re-entrant with_cx must not panic and must observe cancel token");
    }

    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

    /// A box from `lo` to `hi`, mm.
    fn block(lo: [f64; 3], hi: [f64; 3]) -> Brep {
        use scx_num::vector3d::{Point3, Vec3};
        let at = Point3::new(lo[0], lo[1], lo[2]);
        let frame = scx_num::frame::Frame::new(at, Vec3::Z, Vec3::X).expect("frame");
        let size = [0, 1, 2].map(|i| scx_num::units::Length::from_mm(hi[i] - lo[i]));
        Brep::new(with_cx(|cx| scx_make::block(&frame, size, cx)).expect("block").body)
    }

    /// Every face of `body` marked as a round.
    fn all_rounds(body: &Brep) -> Brep {
        let faces: Vec<_> = body.faces().map(|face| (face.id(), BlendFaceKind::Round)).collect();
        body.with_added_blend_marks(faces)
    }

    fn boolean(a: &Brep, b: &Brep, op: scx_boolean::BooleanOp) -> Brep {
        let done =
            with_cx(|cx| scx_boolean::boolean(a.inner(), b.inner(), op, cx)).expect("boolean");
        a.carry_changes(done.body, &done.changes, &[b])
    }

    /// Whether `p` lies on the boundary of the box from `lo` to `hi`.
    fn on_box(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> bool {
        let near = |a: f64, b: f64| (a - b).abs() < 1.0e-6;
        (0..3).all(|i| p[i] > lo[i] - 1.0e-6 && p[i] < hi[i] + 1.0e-6)
            && (0..3).any(|i| near(p[i], lo[i]) || near(p[i], hi[i]))
    }

    /// Each face's inner point with its colour, in face order.
    fn colours(body: &Brep) -> Vec<([f64; 3], Option<[f32; 3]>)> {
        body.faces()
            .map(|face| {
                let p = face.inner_point().expect("a point inside the face");
                ([p.x, p.y, p.z], body.face_colors().get(&face.id()).copied())
            })
            .collect()
    }

    /// Two boxes that cross, so every kind of piece turns up: whole faces, trimmed faces and
    /// faces cut in two.
    const A: ([f64; 3], [f64; 3]) = ([0.0, 0.0, 0.0], [30.0, 10.0, 10.0]);
    const B: ([f64; 3], [f64; 3]) = ([10.0, -5.0, 5.0], [20.0, 15.0, 20.0]);

    #[test]
    fn a_union_keeps_the_face_colours_of_both_bodies() {
        let a = block(A.0, A.1).with_uniform_color(RED);
        let b = block(B.0, B.1).with_uniform_color(BLUE);
        let joined = boolean(&a, &b, scx_boolean::BooleanOp::Union);
        for (p, colour) in colours(&joined) {
            let expected = if on_box(p, A.0, A.1) { RED } else { BLUE };
            assert_eq!(colour, Some(expected), "the face at {p:?}");
        }
    }

    #[test]
    fn a_painted_tool_leaves_the_bodys_own_faces_unpainted() {
        let a = block(A.0, A.1);
        let b = block(B.0, B.1).with_uniform_color(BLUE);
        for op in [scx_boolean::BooleanOp::Union, scx_boolean::BooleanOp::Subtract] {
            let result = boolean(&a, &b, op);
            for (p, colour) in colours(&result) {
                let expected = (!on_box(p, A.0, A.1)).then_some(BLUE);
                assert_eq!(colour, expected, "{op:?}: the face at {p:?}");
            }
        }
    }

    #[test]
    fn a_painted_body_standing_on_another_does_not_paint_the_face_it_stands_on() {
        let plate = ([0.0, 0.0, 0.0], [40.0, 40.0, 5.0]);
        let post = block([15.0, 15.0, 5.0], [25.0, 25.0, 20.0]).with_uniform_color(BLUE);
        let joined = boolean(&block(plate.0, plate.1), &post, scx_boolean::BooleanOp::Union);
        for (p, colour) in colours(&joined) {
            let expected = (!on_box(p, plate.0, plate.1)).then_some(BLUE);
            assert_eq!(colour, expected, "the face at {p:?}");
        }
    }

    #[test]
    fn a_union_keeps_the_blend_marks_of_the_second_body() {
        let joined =
            boolean(&block(A.0, A.1), &all_rounds(&block(B.0, B.1)), scx_boolean::BooleanOp::Union);
        for face in joined.faces() {
            let p = face.inner_point().expect("a point inside the face");
            let p = [p.x, p.y, p.z];
            let marked = joined.blend_marks().contains_key(&face.id());
            assert_eq!(marked, !on_box(p, A.0, A.1), "the face at {p:?}");
        }
    }

    /// Every face of `body` in a colour of its own, `body_index` telling bodies apart.
    fn each_face_its_own_colour(body: &Brep, body_index: u16) -> Brep {
        let colours = body.faces().zip(0_u16..);
        body.with_face_colors(
            colours
                .map(|(face, k)| (face.id(), [f32::from(body_index), f32::from(k), 0.5]))
                .collect(),
        )
    }

    /// Where the kernel does say which face each came from, looking it up by place gives the
    /// same colours and marks: on flat and round bodies that cross, touch along a line, lie
    /// flush or stand on each other.
    #[test]
    fn metadata_found_by_place_is_what_the_kernels_lineage_carries() {
        use scx_num::units::Length;
        use scx_num::vector3d::{Point3, Vec3};
        let at = |x: f64, y: f64, z: f64| {
            scx_num::frame::Frame::new(Point3::new(x, y, z), Vec3::Z, Vec3::X).expect("frame")
        };
        let mm = Length::from_mm;
        let rod = |x, y, z, r, h| {
            Brep::new(
                with_cx(|cx| scx_make::cylinder(&at(x, y, z), mm(r), mm(h), cx)).expect("rod").body,
            )
        };
        let ball = |x, y, z, r| {
            Brep::new(with_cx(|cx| scx_make::sphere(&at(x, y, z), mm(r), cx)).expect("ball").body)
        };
        let cube = block([0.0, 0.0, 0.0], [20.0, 20.0, 20.0]);
        let pairs = [
            ("crossing blocks", block(A.0, A.1), block(B.0, B.1)),
            ("flush blocks", cube.clone(), block([10.0, 5.0, 0.0], [40.0, 15.0, 20.0])),
            ("a rod through a cube", cube.clone(), rod(10.0, 10.0, -5.0, 4.0, 30.0)),
            ("a rod standing on a cube", cube.clone(), rod(10.0, 10.0, 20.0, 4.0, 9.0)),
            ("a rod touching a side from inside", cube.clone(), rod(10.0, 5.0, 10.0, 5.0, 15.0)),
            ("crossing rods", rod(0.0, 0.0, 0.0, 6.0, 20.0), rod(5.0, 0.0, 5.0, 6.0, 20.0)),
            ("rods of one axis", rod(0.0, 0.0, 0.0, 6.0, 20.0), rod(0.0, 0.0, 10.0, 6.0, 20.0)),
            ("a ball in a corner", cube.clone(), ball(20.0, 20.0, 20.0, 6.0)),
            ("a ball touching a side from inside", cube, ball(10.0, 10.0, 15.0, 5.0)),
        ];
        for (name, a, b) in pairs {
            for (a, b) in [(&a, &b), (&b, &a)] {
                let a = all_rounds(&each_face_its_own_colour(a, 1));
                let b = each_face_its_own_colour(b, 2);
                let exact = boolean(&a, &b, scx_boolean::BooleanOp::Union);
                let faces: Vec<_> = exact.faces().map(|face| face.id()).collect();
                let bare = Brep::new(exact.inner().clone());
                let by_place = with_cx(|cx| bare.with_metadata_from(faces, &[&a, &b], cx))
                    .expect("metadata by place");
                assert_eq!(by_place.face_colors(), exact.face_colors(), "{name}");
                assert_eq!(by_place.blend_marks(), exact.blend_marks(), "{name}");
            }
        }
    }

    /// Two slots across a block painted only on top: the one in the top is painted, the one in
    /// the bottom is not, and the block's bare sides stay bare though the slots cut them up.
    #[test]
    fn new_faces_take_the_colour_of_the_painted_face_they_meet() {
        let part = block([0.0, 0.0, 0.0], [30.0, 20.0, 10.0]);
        let top = |face: &Face<'_>| face.inner_point().is_some_and(|p| p.z > 10.0 - 1.0e-9);
        let painted = part.faces().filter(top).map(|face| (face.id(), RED)).collect();
        let part = part.with_face_colors(painted);
        let mut cut = part.clone();
        for tool in [
            block([5.0, -1.0, 7.0], [10.0, 21.0, 11.0]),
            block([20.0, -1.0, -1.0], [25.0, 21.0, 3.0]),
        ] {
            cut = boolean(&cut, &tool, scx_boolean::BooleanOp::Subtract);
        }
        let cut = with_cx(|cx| cut.with_part_colour(&[&part], cx)).expect("colour");
        assert_eq!(cut.faces().count(), 14, "the top and the bottom are each cut in two");
        for face in cut.faces() {
            let p = face.inner_point().expect("a point inside the face");
            let on_top = p.z > 10.0 - 1.0e-9;
            let in_top_slot = p.x > 5.0 - 1.0e-9
                && p.x < 10.0 + 1.0e-9
                && p.z > 7.0 - 1.0e-9
                && p.y > 1.0e-9
                && p.y < 20.0 - 1.0e-9;
            let expected = (on_top || in_top_slot).then_some(RED);
            assert_eq!(cut.face_colors().get(&face.id()).copied(), expected, "the face at {p:?}");
        }
    }
}
