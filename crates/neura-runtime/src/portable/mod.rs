//! Explicit portable f32 execution. Tensors are resident on one backend;
//! host transfers occur only at declared input, scalar and checkpoint boundaries.
pub(crate) mod checkpoint;
pub mod graph;
pub mod kernel;
pub mod reference;
mod value;
#[cfg(feature = "wgpu")]
pub mod wgpu;
pub(crate) use value::Value;
pub(crate) mod vm;

pub const NUMERICAL_CONTRACT: &str = "neura.portable-f32.v1";
