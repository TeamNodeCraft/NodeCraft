//! NodeCraft's shared `Brep` wrapper over `scx_brep::Brep`.
//!
//! `scx_brep::Brep` is an immutable, `Arc`-backed geometric/topological body.
//! Application-level face metadata (Look-node RGB colours and blend-face marks)
//! travels alongside the body in this single wrapper and propagates across every
//! `scx` operation via [`scx_brep::carry`].

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Deref;
use std::sync::Arc;

use scx_brep::op::{Cx, NoTrace, Scratch, Settings};
use scx_brep::{Carry, Changes, Document, FaceId};
use scx_num::budget::Stop;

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

    /// Carry face colours and blend marks from `self` (operand 0) and `operands`
    /// across `changes` onto `new_inner`.
    #[must_use]
    pub fn carry_changes(
        &self,
        new_inner: scx_brep::Brep,
        changes: &Changes,
        operands: &[&Brep],
    ) -> Self {
        let color_ops: Vec<&BTreeMap<FaceId, [f32; 3]>> =
            operands.iter().map(|b| b.face_colors()).collect();
        let mark_ops: Vec<&BTreeMap<FaceId, BlendFaceKind>> =
            operands.iter().map(|b| b.blend_marks()).collect();
        let face_colors = if self.face_colors.is_empty() && color_ops.iter().all(|m| m.is_empty()) {
            Arc::new(BTreeMap::new())
        } else {
            Arc::new(scx_brep::carry(&changes.faces, &self.face_colors, &color_ops, &KeepFirst))
        };
        let blend_marks = if self.blend_marks.is_empty() && mark_ops.iter().all(|m| m.is_empty()) {
            Arc::new(BTreeMap::new())
        } else {
            Arc::new(scx_brep::carry(&changes.faces, &self.blend_marks, &mark_ops, &KeepFirst))
        };
        Self { inner: new_inner, face_colors, blend_marks }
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
}
