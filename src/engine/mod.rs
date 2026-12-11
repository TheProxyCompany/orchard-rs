//! Engine management for PIE (Proxy Inference Engine).

pub mod fetch;
mod install;
pub mod lifecycle;
pub mod multiprocess;

pub use fetch::{EngineFetcher, UpgradeOutcome};
pub use lifecycle::InferenceEngine;
