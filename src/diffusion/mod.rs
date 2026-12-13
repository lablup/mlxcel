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

//! Sampling primitives for flow and diffusion models of any modality.
//!
//! Nothing here knows what the state represents: a solver takes a time grid,
//! an initial state and a velocity function, and guidance combines two
//! predictions over a chosen axis. Velocity functions return `Result`, so a
//! caller can stop between evaluations.
//!
//! - [`adams_bashforth`]: variable-step AB3 with a midpoint start.
//! - [`guidance`]: adaptive projected guidance (APG).
//!
//! The flow-match Euler stepper and the sigma schedules of the image families
//! are in [`crate::imagegen::scheduler`]; its `static_shift` sigmas are a valid
//! grid for the solver here.
//!
//! Used by: ACE-Music

pub mod adams_bashforth;
pub mod guidance;
