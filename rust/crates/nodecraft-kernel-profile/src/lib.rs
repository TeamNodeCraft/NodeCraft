//! Central kernel configuration for NodeCraft (scx).
//!
//! Unlike legacy SolidCore, `scx` is stateless and has no `Kernel` instance or
//! opt-in `UpstreamFixes` flags: every operation takes an immutable `&scx_brep::Brep`
//! and a lightweight [`scx_brep::Document`] / [`scx_brep::op::Cx`].
//!
//! This crate keeps the shared thread-stack constant and lightweight profile
//! accessors so CLI/worker/engine entry points share one configuration point.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use scx_brep::Document;

/// Stack for a thread that runs kernel work.
///
/// Deeply nested geometric operations can overflow a thread's default stack
/// (512 KiB on macOS, 1 MiB on Windows). Every NodeCraft thread that runs
/// kernel operations uses this size.
pub const KERNEL_THREAD_STACK: usize = 8 * 1024 * 1024;

static EXPERIMENTAL_FIXES: AtomicBool = AtomicBool::new(true);
static PROFILE_GENERATION: AtomicU64 = AtomicU64::new(1);

/// The standard `scx` document settings (default resolution).
#[must_use]
pub fn document() -> Document {
    Document::default()
}

/// Compatibility shim: `scx` has no opt-in fix flags, so this returns an empty list.
#[must_use]
pub fn fix_names() -> Vec<&'static str> {
    Vec::new()
}

/// Compatibility shim for CLI/worker `--kernel-fixes` flag.
///
/// `scx` has no opt-in fix flags, so `document()` is unaffected and
/// `PROFILE_GENERATION` does not need to bump.
pub fn configure_experimental_fixes(enabled: bool) {
    EXPERIMENTAL_FIXES.store(enabled, Ordering::Relaxed);
}

/// Monotonic generation counter for cache keys.
#[must_use]
pub fn profile_generation() -> u64 {
    PROFILE_GENERATION.load(Ordering::Relaxed)
}

#[must_use]
pub fn experimental_fixes_enabled() -> bool {
    EXPERIMENTAL_FIXES.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_document_has_positive_resolution() {
        let doc = document();
        assert!(doc.resolution().zone().mm() > 0.0);
    }
}
