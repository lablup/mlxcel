// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Every shard of a checkpoint, addressed by tensor name (issue #4191).
//!
//! The weight upload used to read each tensor and its quantization companions
//! (`.scales`, `.biases`) from one shard. Real checkpoints break that:
//! `olmo-3.1-32b-think-4bit` stores `model.layers.37.mlp.up_proj.biases` in
//! shard 3 while the `.weight` and `.scales` are in shard 2, and stock
//! Mixtral / Qwen1.5-MoE conversions store one tensor per expert where the
//! graph takes the stacked `switch_mlp` bank. [`Shards`] maps every shard once
//! and resolves any name in any shard; [`Shards::tensor_or_restack`]
//! synthesizes a stacked expert tensor from its per-expert sources, named by
//! the shared rule in `mlxcel_model_spec::expert_layout` that the MLX loader
//! stacks with too.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

/// One tensor read from a checkpoint: a view into a shard, or a stacked
/// expert bank assembled from per-expert tensors.
#[derive(Debug)]
pub(crate) struct TensorRef<'a> {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Cow<'a, [u8]>,
}

impl TensorRef<'_> {
    pub(crate) fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub(crate) fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub(crate) fn data(&self) -> &[u8] {
        &self.data
    }
}

/// Map each shard file read-only. The maps outlive the [`Shards`] built on them.
pub(crate) fn map_shards(paths: &[PathBuf]) -> Result<Vec<Mmap>, String> {
    paths
        .iter()
        .map(|path| {
            let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            // Safety: the checkpoint is opened read-only and the map lives for
            // the upload; nothing in this process writes the file.
            unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap {}: {e}", path.display()))
        })
        .collect()
}

/// The per-expert tensors that stack into one `[experts, ...]` bank.
struct ExpertStack {
    sources: Vec<String>,
    dtype: Dtype,
    shape: Vec<usize>,
}

/// All shards of a checkpoint with a name index over them.
pub(crate) struct Shards<'a> {
    paths: &'a [PathBuf],
    views: Vec<SafeTensors<'a>>,
    index: HashMap<String, usize>,
    duplicates: HashMap<String, (usize, usize)>,
}

impl<'a> Shards<'a> {
    /// Parse every shard header and index its tensor names. A name stored in
    /// two shards is recorded, not refused, so only a graph weight that is
    /// actually read fails on it ([`Self::duplicate`]).
    pub(crate) fn new(paths: &'a [PathBuf], maps: &'a [Mmap]) -> Result<Self, String> {
        let mut views = Vec::with_capacity(maps.len());
        let mut index = HashMap::new();
        let mut duplicates = HashMap::new();
        for (shard, (path, map)) in paths.iter().zip(maps).enumerate() {
            let view = SafeTensors::deserialize(map)
                .map_err(|e| format!("parse {}: {e}", path.display()))?;
            for name in view.names() {
                if let Some(&first) = index.get(name) {
                    duplicates.entry(name.to_string()).or_insert((first, shard));
                } else {
                    index.insert(name.to_string(), shard);
                }
            }
            views.push(view);
        }
        Ok(Self {
            paths,
            views,
            index,
            duplicates,
        })
    }

    /// Whether any shard stores `name`.
    pub(crate) fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// The shard storing `name` (the first one, if duplicated).
    pub(crate) fn shard_of(&self, name: &str) -> Option<&'a Path> {
        let paths = self.paths;
        self.index.get(name).map(|&i| paths[i].as_path())
    }

    /// The two shards that both store `name`, if any.
    pub(crate) fn duplicate(&self, name: &str) -> Option<(&Path, &Path)> {
        self.duplicates
            .get(name)
            .map(|&(a, b)| (self.paths[a].as_path(), self.paths[b].as_path()))
    }

    /// The tensor `name`, from whichever shard stores it.
    pub(crate) fn tensor(&self, name: &str) -> Result<TensorRef<'a>, String> {
        let shard = *self
            .index
            .get(name)
            .ok_or_else(|| format!("checkpoint has no tensor {name}"))?;
        let view = self.views[shard]
            .tensor(name)
            .map_err(|e| format!("{name} in {}: {e}", self.paths[shard].display()))?;
        Ok(TensorRef {
            dtype: view.dtype(),
            shape: view.shape().to_vec(),
            data: Cow::Borrowed(view.data()),
        })
    }

    /// The per-expert sources of a stacked expert name, or `None` when the
    /// checkpoint stores the name itself or has no per-expert form of it.
    pub(crate) fn expert_sources(
        &self,
        name: &str,
        experts: Option<usize>,
    ) -> Result<Option<Vec<String>>, String> {
        if self.has(name) {
            return Ok(None);
        }
        mlxcel_model_spec::expert_layout::per_expert_sources(name, experts, &|n| self.has(n))
    }

    /// The checked per-expert stack behind `name`, from headers alone, or
    /// `None` when [`Self::expert_sources`] finds none. No source may be
    /// stored twice, and all must share one dtype and shape; `experts` is the config's
    /// expert count, checked against the sources found.
    fn expert_stack(
        &self,
        name: &str,
        experts: Option<usize>,
    ) -> Result<Option<ExpertStack>, String> {
        let Some(sources) = self.expert_sources(name, experts)? else {
            return Ok(None);
        };
        let first = self.tensor(&sources[0])?;
        for source in &sources {
            if let Some((a, b)) = self.duplicate(source) {
                return Err(format!(
                    "{name}: expert tensor {source} is stored in both {} and {}; refusing to \
                     pick one to stack",
                    a.display(),
                    b.display()
                ));
            }
            let part = self.tensor(source)?;
            if part.dtype() != first.dtype() || part.shape() != first.shape() {
                return Err(format!(
                    "{name}: expert tensor {source} is {:?} {:?}, but {} is {:?} {:?}; every \
                     expert must share one dtype and shape to stack",
                    part.dtype(),
                    part.shape(),
                    sources[0],
                    first.dtype(),
                    first.shape()
                ));
            }
        }
        let mut shape = Vec::with_capacity(first.shape().len() + 1);
        shape.push(sources.len());
        shape.extend_from_slice(first.shape());
        Ok(Some(ExpertStack {
            dtype: first.dtype(),
            shape,
            sources,
        }))
    }

    /// The dtype and shape [`Self::tensor_or_restack`] would return for `name`,
    /// from headers alone: no tensor data is read or copied. `None` when the
    /// checkpoint has no such tensor in either form.
    pub(crate) fn header_or_restack(
        &self,
        name: &str,
        experts: Option<usize>,
    ) -> Result<Option<(Dtype, Vec<usize>)>, String> {
        if self.has(name) {
            let t = self.tensor(name)?;
            return Ok(Some((t.dtype, t.shape)));
        }
        Ok(self
            .expert_stack(name, experts)?
            .map(|stack| (stack.dtype, stack.shape)))
    }

    /// The tensor `name`, or the `[experts, ...]` stack of its per-expert
    /// sources when the checkpoint stores experts one tensor each, under the
    /// checks of [`Self::expert_stack`].
    pub(crate) fn tensor_or_restack(
        &self,
        name: &str,
        experts: Option<usize>,
    ) -> Result<TensorRef<'a>, String> {
        let Some(stack) = self.expert_stack(name, experts)? else {
            return self.tensor(name);
        };
        let per_expert = self.tensor(&stack.sources[0])?.data().len();
        let capacity = per_expert.checked_mul(stack.sources.len()).ok_or_else(|| {
            format!(
                "{name}: stacking {} experts of {per_expert} bytes each overflows the buffer size",
                stack.sources.len()
            )
        })?;
        let mut data = Vec::with_capacity(capacity);
        for source in &stack.sources {
            data.extend_from_slice(self.tensor(source)?.data());
        }
        Ok(TensorRef {
            dtype: stack.dtype,
            shape: stack.shape,
            data: Cow::Owned(data),
        })
    }

    /// Whether `name` resolves, directly or as a per-expert restack.
    pub(crate) fn resolves(&self, name: &str, experts: Option<usize>) -> Result<bool, String> {
        Ok(self.has(name) || self.expert_sources(name, experts)?.is_some())
    }
}

#[cfg(test)]
#[path = "checkpoint_shards_tests.rs"]
pub(crate) mod tests;
