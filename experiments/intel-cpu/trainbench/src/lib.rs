//! Frozen-config TinyStories training benchmark for Burn on CPU.
//!
//! `prepare` tokenizes the dataset, `train` runs the frozen configuration with per-phase timing
//! and `compare` checks a candidate run against recorded baseline runs.

pub mod config;
pub mod data;
pub mod model;
pub mod opbench;
pub mod profile;
pub mod report;
pub mod run;
pub mod stats;
