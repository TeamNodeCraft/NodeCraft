//! Shared `scx` session context, cancellation tokens, validation mode, and error mapping.

use std::cell::Cell;
use std::fmt::{self, Display};

use scx_brep::op::{Cx, NoTrace, Scratch, Settings};
use scx_num::error::ErrorKind;

use crate::{Brep, SolidBody};

/// Cancellation tokens backed by `scx_num::budget::Stop`.
pub mod cancel {
    use std::cell::RefCell;
    use std::sync::Arc;

    use scx_num::budget::Stop;

    /// A cloneable cancellation token shared between the scheduler and worker threads.
    #[derive(Clone, Debug, Default)]
    pub struct Token {
        stop: Arc<Stop>,
    }

    impl Token {
        #[must_use]
        pub fn new() -> Self {
            Self { stop: Arc::new(Stop::new()) }
        }

        pub fn cancel(&self) {
            self.stop.set();
        }

        #[must_use]
        pub fn is_cancelled(&self) -> bool {
            self.stop.is_set()
        }

        #[must_use]
        pub fn stop(&self) -> &Stop {
            &self.stop
        }
    }

    thread_local! {
        static CURRENT: RefCell<Option<Arc<Stop>>> = const { RefCell::new(None) };
    }

    /// Run `f` with `token` installed as the current thread's cancellation flag.
    pub fn within<R>(token: &Token, f: impl FnOnce() -> R) -> R {
        struct Restore(Option<Arc<Stop>>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT.with(|cell| *cell.borrow_mut() = self.0.take());
            }
        }
        let previous = CURRENT.with(|cell| cell.borrow_mut().replace(Arc::clone(&token.stop)));
        let _restore = Restore(previous);
        f()
    }

    /// The current thread's [`Stop`] handle (or a fresh unset [`Stop`]).
    #[must_use]
    pub fn current_stop() -> Arc<Stop> {
        CURRENT
            .with(|cell| cell.borrow().as_ref().cloned().unwrap_or_else(|| Arc::new(Stop::new())))
    }
}

/// Which proofs operations take while an application runs the calls of one node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Validation {
    #[default]
    EachStep,
    EachNode,
}

thread_local! {
    static VALIDATION: Cell<Validation> = const { Cell::new(Validation::EachStep) };
}

/// Run `f` with `mode` deciding which proofs the operations on this thread take.
pub fn validating<R>(mode: Validation, f: impl FnOnce() -> R) -> R {
    struct Restore(Validation);
    impl Drop for Restore {
        fn drop(&mut self) {
            VALIDATION.with(|current| current.set(self.0));
        }
    }
    let previous = VALIDATION.with(|current| current.replace(mode));
    let _restore = Restore(previous);
    f()
}

/// The proof mode the operations on this thread run under.
#[must_use]
pub fn validation() -> Validation {
    VALIDATION.with(Cell::get)
}

/// The operation that met an error, so the message can name the feature the user ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    Body,
    Blend,
    Boolean,
    Check,
    Extrude,
    Loft,
    Offset,
    Shell,
}

impl OpKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Body => "body",
            Self::Blend => "blend",
            Self::Boolean => "boolean",
            Self::Check => "check",
            Self::Extrude => "extrude",
            Self::Loft => "loft",
            Self::Offset => "offset",
            Self::Shell => "shell",
        }
    }
}

/// Why an `scx` session call failed.
#[derive(Debug, Clone, PartialEq)]
pub enum SessionError {
    Cancelled,
    Invalid(String),
    Kernel(String),
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "cancelled"),
            Self::Invalid(message) => write!(f, "invalid: {message}"),
            Self::Kernel(message) => write!(f, "scx: {message}"),
        }
    }
}

impl std::error::Error for SessionError {}

/// Map any `scx` error (carrying an [`ErrorKind`] and a [`Display`] message) to [`SessionError`].
pub fn map_scx_error(op: OpKind, kind: ErrorKind, error: impl Display) -> SessionError {
    match kind {
        ErrorKind::Cancelled => SessionError::Cancelled,
        ErrorKind::Refused => SessionError::Invalid(format!("{}: {error}", op.label())),
        ErrorKind::Unsupported => {
            SessionError::Invalid(format!("{} (not yet supported): {error}", op.label()))
        }
        ErrorKind::Exhausted => {
            SessionError::Kernel(format!("{} ran out of work budget: {error}", op.label()))
        }
        ErrorKind::Defect => SessionError::Kernel(format!("{}: {error}", op.label())),
    }
}

/// Check depth level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CheckLevel {
    Topology,
    #[default]
    Geometry,
    Full,
}

/// Validity check report from `scx_check::check`.
#[derive(Clone, Debug)]
pub struct CheckReport {
    pub valid: bool,
    pub findings: Vec<String>,
    pub undecided: Vec<String>,
}

impl CheckReport {
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.valid
    }
}

impl fmt::Display for CheckReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.valid {
            return f.write_str("valid");
        }
        let mut first = true;
        for item in self.findings.iter().chain(&self.undecided) {
            if !first {
                f.write_str("; ")?;
            }
            first = false;
            f.write_str(item)?;
        }
        Ok(())
    }
}

/// A reusable `scx` session holding a [`Scratch`] memo for one worker or node.
#[derive(Default)]
pub struct ScxSession {
    scratch: Scratch,
}

impl ScxSession {
    #[must_use]
    pub fn new() -> Self {
        Self { scratch: Scratch::new() }
    }

    /// Run `f` with an [`scx_brep::op::Cx`] wired to NodeCraft's document settings,
    /// this session's [`Scratch`] memo, and the current thread's [`cancel::current_stop`].
    pub fn with_cx<R>(&mut self, f: impl FnOnce(&mut Cx<'_>) -> R) -> R {
        let doc = nodecraft_kernel_profile::document();
        let settings = Settings::new();
        let stop = cancel::current_stop();
        let mut cx = Cx::new(&doc, &settings, &mut self.scratch, &stop, &NoTrace);
        f(&mut cx)
    }

    /// Prove and check a solid body.
    pub fn check_body(
        &mut self,
        body: &SolidBody,
        level: CheckLevel,
    ) -> Result<CheckReport, SessionError> {
        body.prove()?;
        self.check(body.brep(), level)
    }

    /// Run `scx_check::check` on `brep`.
    pub fn check(&mut self, brep: &Brep, _level: CheckLevel) -> Result<CheckReport, SessionError> {
        let findings = self
            .with_cx(|cx| scx_check::check(brep.inner(), cx, scx_check::Scope::default()))
            .map_err(|error| map_scx_error(OpKind::Check, error.kind(), &error))?;
        let valid = findings.is_clean();
        let list = findings.list.iter().map(|f| format!("{f:?}")).collect();
        let undecided = findings.undecided.iter().map(|u| format!("{u:?}")).collect();
        Ok(CheckReport { valid, findings: list, undecided })
    }
}
