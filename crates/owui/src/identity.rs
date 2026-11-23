//! Domain-qualified external handles and non-wrapping domain allocation.
//!
//! External handles pair an allocated domain identifier with a local `slotmap` key:
//! - [`crate::window::WindowId`] uses [`SessionDomain`] so handles from one
//!   [`crate::application::Application`] run cannot address windows in another run.
//! - [`crate::element::ElementId`] uses [`TreeDomain`] so handles from one mounted
//!   window tree cannot collide with identically numbered slots in another window.

use std::sync::atomic::{AtomicU64, Ordering};

slotmap::new_key_type! {
    pub(crate) struct WindowSlotKey;
    pub(crate) struct NodeSlotKey;
    pub(crate) struct TimerSlotKey;
}

static NEXT_SESSION_DOMAIN: AtomicU64 = AtomicU64::new(1);
static NEXT_TREE_DOMAIN: AtomicU64 = AtomicU64::new(1);

fn allocate_non_wrapping(counter: &AtomicU64, kind: &str) -> u64 {
    counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .unwrap_or_else(|_| panic!("{kind} domain space exhausted"))
}

/// Identifies one `Application` session instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SessionDomain(u64);

impl SessionDomain {
    pub(crate) fn allocate() -> Self {
        Self(allocate_non_wrapping(&NEXT_SESSION_DOMAIN, "session"))
    }
}

/// Identifies one mounted element tree instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TreeDomain(u64);

impl TreeDomain {
    pub(crate) fn allocate() -> Self {
        Self(allocate_non_wrapping(&NEXT_TREE_DOMAIN, "element tree"))
    }
}
