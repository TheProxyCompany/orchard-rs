//! Model management for Orchard.

pub(crate) mod hf;
pub mod registry;
pub mod resolver;

pub use registry::{ModelEntry, ModelInfo, ModelLoadState, ModelRegistry};
pub use resolver::{ModelResolver, ResolvedModel};
pub mod catalog;
pub mod operations;
