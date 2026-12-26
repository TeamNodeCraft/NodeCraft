//! A solid body: NodeCraft's immutable `scx` B-rep handle with shared volume,
//! bounding-box, and contract-proof memos.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use scx_brep::Contacts;
use scx_brep::op::{Cx, NoTrace, Scratch, Settings};
use scx_mass::{RelAccuracy, volume};
use scx_num::budget::Budget;

use crate::Brep;
use crate::session::{OpKind, SessionError, cancel, map_scx_error};

/// An exact axis-aligned box: the least corner, then the greatest.
pub type Bounds = ([f64; 3], [f64; 3]);

/// The proof standing for one body: unknown, proved a valid outward solid,
/// refused with the failing test's message, or undecided with the kernel's honest sentence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofState {
    Unknown,
    Proved,
    Refused(String),
    Undecided(String),
}

/// One solid body: the shared `scx` B-rep, its volume/bounds memos, and shared proof state.
#[derive(Clone, Debug)]
pub struct SolidBody {
    brep: Arc<Brep>,
    volume: Arc<Mutex<Option<f64>>>,
    bounds: Arc<Mutex<Option<Bounds>>>,
    proof: Arc<OnceLock<ProofState>>,
    attempts: Arc<AtomicUsize>,
}

impl SolidBody {
    /// A solid body of `brep`, with no proof yet.
    #[must_use]
    pub fn new(brep: Brep) -> SolidBody {
        SolidBody::from_arc(Arc::new(brep))
    }

    /// A solid body sharing `brep` (one display body, many placed instances).
    #[must_use]
    pub fn from_arc(brep: Arc<Brep>) -> SolidBody {
        let proof = Arc::new(OnceLock::new());
        if brep.inner().contract_proof().is_some() {
            let _ = proof.set(ProofState::Proved);
        }
        SolidBody {
            brep,
            volume: Arc::new(Mutex::new(None)),
            bounds: Arc::new(Mutex::new(None)),
            proof,
            attempts: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Construct a `SolidBody` from an operation result, optionally marking it proved.
    #[must_use]
    pub fn from_result(brep: Brep, proved: bool) -> SolidBody {
        let solid = SolidBody::new(brep);
        if proved && solid.brep.is_solid() {
            solid.write_proof(ProofState::Proved);
        }
        solid
    }

    /// This body's shared proof state.
    #[must_use]
    pub fn proof_state(&self) -> ProofState {
        self.proof.get().cloned().unwrap_or(ProofState::Unknown)
    }

    /// Whether the body is already proved a valid outward solid.
    #[must_use]
    pub fn is_proved(&self) -> bool {
        matches!(self.proof_state(), ProofState::Proved)
    }

    /// Whether no proof or refusal has been decided for this body yet.
    #[must_use]
    pub fn needs_proof(&self) -> bool {
        self.proof.get().is_none()
    }

    /// Whether the body was refused, and the test the proof named.
    #[must_use]
    pub fn refused(&self) -> Option<String> {
        match self.proof_state() {
            ProofState::Refused(reason) => Some(reason),
            ProofState::Unknown | ProofState::Proved | ProofState::Undecided(_) => None,
        }
    }

    /// Whether the kernel could not decide the body's proof.
    #[must_use]
    pub fn undecided(&self) -> Option<String> {
        match self.proof_state() {
            ProofState::Undecided(reason) => Some(reason),
            ProofState::Unknown | ProofState::Proved | ProofState::Refused(_) => None,
        }
    }

    /// How many times a proof was attempted for this body.
    #[must_use]
    pub fn proof_attempts(&self) -> usize {
        self.attempts.load(Ordering::Relaxed)
    }

    /// A stable identity for the shared proof state.
    #[must_use]
    pub fn proof_id(&self) -> usize {
        Arc::as_ptr(&self.proof) as usize
    }

    fn write_proof(&self, state: ProofState) {
        let _ = self.proof.set(state);
    }

    /// Carry a proof from `source` when this body is a rigid transform or clone of it.
    pub fn carry_proof_from(&self, source: &SolidBody) {
        if matches!(source.proof_state(), ProofState::Proved) {
            let _ = self.proof.set(ProofState::Proved);
        }
    }

    /// The shared B-rep.
    #[must_use]
    pub fn brep(&self) -> &Brep {
        &self.brep
    }

    /// Whether this is `other` itself, not an equal body made again. An operation that leaves
    /// a body as it was hands back the body it was given.
    #[must_use]
    pub fn is_same(&self, other: &SolidBody) -> bool {
        Arc::ptr_eq(&self.brep, &other.brep)
    }

    /// The shared allocation itself.
    #[must_use]
    pub fn shared(&self) -> Arc<Brep> {
        Arc::clone(&self.brep)
    }

    /// Unwrap or clone the B-rep (O(1) because `scx_brep::Brep` is `Arc`-backed).
    pub fn into_brep(self) -> Result<Brep, SessionError> {
        Ok(Arc::try_unwrap(self.brep).unwrap_or_else(|shared| (*shared).clone()))
    }

    /// Prove that this body is a valid outward solid under `scx_check::contract`.
    pub fn prove(&self) -> Result<(), SessionError> {
        match self.proof_state() {
            ProofState::Proved => return Ok(()),
            ProofState::Refused(reason) | ProofState::Undecided(reason) => {
                return Err(SessionError::Invalid(reason));
            }
            ProofState::Unknown => {}
        }
        if !self.brep.is_solid() {
            let reason = "body is not a closed solid".to_owned();
            self.write_proof(ProofState::Refused(reason.clone()));
            return Err(SessionError::Invalid(reason));
        }
        self.attempts.fetch_add(1, Ordering::Relaxed);
        let doc = nodecraft_kernel_profile::document();
        let settings = Settings::new();
        let mut scratch = Scratch::new();
        let stop = cancel::current_stop();
        let mut cx = Cx::new(&doc, &settings, &mut scratch, &stop, &NoTrace);
        match scx_check::contract(self.brep.inner(), &mut cx, Contacts::default()) {
            Ok(_proved) => {
                self.write_proof(ProofState::Proved);
                Ok(())
            }
            Err(error) => {
                let kind = error.kind();
                let mapped = map_scx_error(OpKind::Body, kind, &error);
                if matches!(mapped, SessionError::Cancelled) {
                    return Err(mapped);
                }
                let reason = error.to_string();
                if matches!(kind, scx_num::error::ErrorKind::Exhausted) {
                    self.write_proof(ProofState::Undecided(reason));
                } else {
                    self.write_proof(ProofState::Refused(reason));
                }
                Err(mapped)
            }
        }
    }

    /// Exact volume (mm³), memoised across clones.
    pub fn volume(&self) -> Result<f64, SessionError> {
        if let Some(cached) = *self.volume.lock().unwrap_or_else(|e| e.into_inner()) {
            return Ok(cached);
        }
        let mut scratch = Scratch::new();
        let mut budget = Budget::unlimited();
        let stop = cancel::current_stop();
        let rel =
            RelAccuracy::new(1.0e-6).map_err(|error| SessionError::Kernel(error.to_string()))?;
        let measured = volume(self.brep.inner(), rel, &mut scratch, &mut budget, &stop)
            .map_err(|error| map_scx_error(OpKind::Body, error.kind(), &error))?;
        let value = measured.value;
        *self.volume.lock().unwrap_or_else(|e| e.into_inner()) = Some(value);
        Ok(value)
    }

    /// Exact axis-aligned bounding box, memoised across clones.
    pub fn bounds(&self) -> Result<Bounds, SessionError> {
        if let Some(cached) = *self.bounds.lock().unwrap_or_else(|e| e.into_inner()) {
            return Ok(cached);
        }
        let ext = self
            .brep
            .bounds()
            .ok_or_else(|| SessionError::Invalid("body has no finite bounding box".to_owned()))?;
        *self.bounds.lock().unwrap_or_else(|e| e.into_inner()) = Some(ext);
        Ok(ext)
    }
}
