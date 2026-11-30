//! Values used by the portable executor. Formatting tensors never reads device memory.
use super::{
    graph::{Context, Tensor},
    kernel::DType,
};
use std::sync::Arc;
#[derive(Clone, Debug)]
pub(crate) enum Value {
    Unit,
    Bool(bool),
    Int(i64),
    Float(f32),
    Str(Arc<str>),
    Tensor(Tensor),
    Tuple(Arc<[Value]>),
    List(Arc<[Value]>),
    Range(i64),
}
impl Value {
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Self::Unit => "unit",
            Self::Bool(_) => "bool",
            Self::Int(_) => "i64",
            Self::Float(_) => "f32",
            Self::Str(_) => "str",
            Self::Tensor(_) => "Tensor",
            Self::Tuple(_) => "tuple",
            Self::List(_) => "list",
            Self::Range(_) => "range",
        }
    }
    pub(crate) fn detach(&self) -> Self {
        match self {
            Self::Tensor(t) => Self::Tensor(t.detach()),
            Self::Tuple(xs) => Self::Tuple(xs.iter().map(Self::detach).collect()),
            Self::List(xs) => Self::List(xs.iter().map(Self::detach).collect()),
            v => v.clone(),
        }
    }
    pub(crate) fn rebind(&self, context: &Context) -> Result<Self, String> {
        Ok(match self {
            Self::Tensor(t) => Self::Tensor(t.rebind(context)?),
            Self::Tuple(xs) => Self::Tuple(
                xs.iter()
                    .map(|v| v.rebind(context))
                    .collect::<Result<Vec<_>, _>>()?
                    .into(),
            ),
            Self::List(xs) => Self::List(
                xs.iter()
                    .map(|v| v.rebind(context))
                    .collect::<Result<Vec<_>, _>>()?
                    .into(),
            ),
            v => v.clone(),
        })
    }
    pub(crate) fn shape(&self) -> Option<&[usize]> {
        if let Self::Tensor(t) = self {
            Some(t.shape())
        } else {
            None
        }
    }
    pub(crate) fn dtype(&self) -> Option<&'static str> {
        if let Self::Tensor(t) = self {
            Some(match t.dtype() {
                DType::F32 => "f32",
                DType::I64 => "i64",
            })
        } else {
            None
        }
    }
    pub(crate) fn get(&self, i: usize) -> Option<Self> {
        match self {
            Self::Tuple(xs) | Self::List(xs) => xs.get(i).cloned(),
            _ => None,
        }
    }
    pub(crate) fn len(&self) -> Option<usize> {
        match self {
            Self::Tuple(xs) | Self::List(xs) => Some(xs.len()),
            _ => None,
        }
    }
    pub(crate) fn tensor(&self) -> Result<&Tensor, String> {
        if let Self::Tensor(t) = self {
            Ok(t)
        } else {
            Err(format!("Expected Tensor, got {}", self.kind()))
        }
    }
    pub(crate) fn int(&self) -> Result<i64, String> {
        if let Self::Int(v) = self {
            Ok(*v)
        } else {
            Err(format!("Expected i64, got {}", self.kind()))
        }
    }
    pub(crate) fn float(&self) -> Result<f32, String> {
        if let Self::Float(v) = self {
            Ok(*v)
        } else {
            Err(format!("Expected f32, got {}", self.kind()))
        }
    }
    pub(crate) fn boolean(&self) -> Result<bool, String> {
        if let Self::Bool(v) = self {
            Ok(*v)
        } else {
            Err(format!("Expected bool, got {}", self.kind()))
        }
    }
    pub(crate) fn string(&self) -> Result<&str, String> {
        if let Self::Str(v) = self {
            Ok(v)
        } else {
            Err(format!("Expected str, got {}", self.kind()))
        }
    }
}
