//! Versioned configuration for the miniature decoder and its reference attention.

use burn::{
    config::Config,
    serde::{Deserialize, Serialize},
};
use std::fmt;

use crate::race::{RaceMode, ReferenceInputError, checked_reference_dimensions};

const RUN_SCHEMA_VERSION: u32 = 1;
const RACE_SEMANTICS_VERSION: u32 = 1;
const SMOKE_REFERENCE_BUDGET: usize = 16 * 1024 * 1024;

/// A complete run configuration, serialized as JSON with Burn's configuration API.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct RunConfig {
    pub schema_version: u32,
    pub model: ModelConfig,
    pub attention: AttentionConfig,
    pub execution: ExecutionConfig,
}

impl Config for RunConfig {}

/// Shared model geometry for all supported attention modes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct ModelConfig {
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub ffn_width: usize,
    pub vocab_size: usize,
    pub max_positions: usize,
    pub rotary_dim: usize,
    pub rotary_base: f32,
}

/// Selects the attention semantics and the settings supported by that mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    crate = "burn::serde",
    tag = "mode",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum AttentionConfig {
    Exact {},
    RacePaperRatio {
        semantics_version: u32,
        tables: usize,
        planes_per_table: usize,
        beta: PaperBeta,
    },
    RaceRepoBucketMean {
        semantics_version: u32,
        tables: usize,
        planes_per_table: usize,
    },
}

/// V1 PaperRatio scale profiles. Both start with an effective beta of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    crate = "burn::serde",
    tag = "kind",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum PaperBeta {
    Fixed {},
    Learned {},
}

/// Runtime settings for the Flex reference.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct ExecutionConfig {
    pub device: RunDevice,
    /// Logical RACE forward budget in bytes. Exact attention omits this setting.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_budget_bytes: Option<usize>,
}

/// Supported execution devices for this example.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", rename_all = "snake_case")]
pub enum RunDevice {
    Flex,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            schema_version: RUN_SCHEMA_VERSION,
            model: ModelConfig {
                width: 64,
                heads: 4,
                kv_heads: 4,
                head_dim: 16,
                layers: 2,
                ffn_width: 128,
                vocab_size: 64,
                max_positions: 64,
                rotary_dim: 16,
                rotary_base: 10_000.0,
            },
            attention: AttentionConfig::RacePaperRatio {
                semantics_version: RACE_SEMANTICS_VERSION,
                tables: 3,
                planes_per_table: 3,
                beta: PaperBeta::Fixed {},
            },
            execution: ExecutionConfig {
                device: RunDevice::Flex,
                reference_budget_bytes: Some(SMOKE_REFERENCE_BUDGET),
            },
        }
    }
}

/// Why a decoded run configuration cannot be used.
#[derive(Debug)]
pub enum ConfigValidationError {
    Invalid(String),
    Reference(ReferenceInputError),
}

impl fmt::Display for ConfigValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => f.write_str(reason),
            Self::Reference(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for ConfigValidationError {}

impl RunConfig {
    /// Validate model and attention settings without constructing a device or tensors.
    /// A RACE budget must fit one sequence at the configured context limit.
    pub fn validate(&self) -> Result<(), ConfigValidationError> {
        if self.schema_version != RUN_SCHEMA_VERSION {
            return Err(invalid(format!(
                "unsupported run schema_version {}",
                self.schema_version
            )));
        }
        self.model.validate()?;

        let (mode, learned, semantics_version, tables, bits) = match self.attention {
            AttentionConfig::Exact {} => {
                if self.execution.reference_budget_bytes.is_some() {
                    return Err(invalid(
                        "reference_budget_bytes is only supported for RACE attention",
                    ));
                }
                let heads = self.model.heads;
                let positions = self.model.max_positions;
                let scores = heads
                    .checked_mul(positions)
                    .and_then(|n| n.checked_mul(positions));
                if !fits_fp32(scores) {
                    return Err(invalid(format!(
                        "exact attention score shape [{heads}, {positions}, {positions}] overflows FP32 storage"
                    )));
                }
                return Ok(());
            }
            AttentionConfig::RacePaperRatio {
                semantics_version,
                tables,
                planes_per_table,
                beta,
            } => (
                RaceMode::PaperRatio,
                matches!(beta, PaperBeta::Learned {}),
                semantics_version,
                tables,
                planes_per_table,
            ),
            AttentionConfig::RaceRepoBucketMean {
                semantics_version,
                tables,
                planes_per_table,
            } => (
                RaceMode::RepoBucketMean,
                false,
                semantics_version,
                tables,
                planes_per_table,
            ),
        };

        if semantics_version != RACE_SEMANTICS_VERSION {
            return Err(invalid(format!(
                "unsupported RACE semantics_version {semantics_version}"
            )));
        }
        if tables == 0 || bits == 0 {
            return Err(invalid("RACE tables and planes_per_table must be positive"));
        }
        let budget = self
            .execution
            .reference_budget_bytes
            .ok_or_else(|| invalid("reference_budget_bytes is required for RACE attention"))?;
        let model = &self.model;
        checked_reference_dimensions(
            [1, model.heads, model.max_positions, model.head_dim],
            [tables, bits, model.head_dim],
            Some(mode),
            learned,
            budget,
        )
        .map_err(ConfigValidationError::Reference)?;
        Ok(())
    }
}

impl ModelConfig {
    fn validate(&self) -> Result<(), ConfigValidationError> {
        for (name, value) in [
            ("width", self.width),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("head_dim", self.head_dim),
            ("layers", self.layers),
            ("ffn_width", self.ffn_width),
            ("vocab_size", self.vocab_size),
            ("max_positions", self.max_positions),
            ("rotary_dim", self.rotary_dim),
        ] {
            if value == 0 {
                return Err(invalid(format!("model.{name} must be positive")));
            }
        }

        let width = self
            .heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| invalid("model.heads × model.head_dim overflows"))?;
        if self.width != width {
            return Err(invalid(format!(
                "model.width must equal heads × head_dim ({width})"
            )));
        }
        if self.kv_heads != self.heads {
            return Err(invalid("model.kv_heads must equal model.heads"));
        }
        if !self.head_dim.is_multiple_of(2) || self.rotary_dim != self.head_dim {
            return Err(invalid(
                "RoPE requires even model.head_dim and model.rotary_dim equal to model.head_dim",
            ));
        }
        if !self.rotary_base.is_finite() || self.rotary_base <= 0.0 {
            return Err(invalid("model.rotary_base must be finite and positive"));
        }
        // Burn forms each RoPE frequency as exp(log(base) * exponent).recip().
        // The two endpoint exponents bound the powers and frequencies of the whole head.
        let max_exponent = (self.rotary_dim - 2) as f32 / self.rotary_dim as f32;
        let end_power = (self.rotary_base.ln() * max_exponent).exp();
        let max_frequency = end_power.recip().max(1.0);
        let last_angle = max_frequency * (self.max_positions - 1) as f32;
        if !end_power.is_finite() || !last_angle.is_finite() {
            return Err(invalid(
                "model rotary geometry produces non-finite FP32 frequencies or angles",
            ));
        }

        for (name, rows, columns) in [
            ("token embedding", self.vocab_size, self.width),
            ("rotary positions", self.max_positions, self.rotary_dim),
            ("sequence activations", self.max_positions, self.width),
            (
                "feed-forward activations",
                self.max_positions,
                self.ffn_width,
            ),
            ("output logits", self.max_positions, self.vocab_size),
        ] {
            if !fits_fp32(rows.checked_mul(columns)) {
                return Err(invalid(format!(
                    "model {name} shape [{rows}, {columns}] overflows FP32 storage"
                )));
            }
        }

        // Four attention projections and two FFN projections per decoder layer.
        let attention_weights = self
            .width
            .checked_mul(self.width)
            .and_then(|n| n.checked_mul(4));
        let ffn_weights = self
            .width
            .checked_mul(self.ffn_width)
            .and_then(|n| n.checked_mul(2));
        let decoder_weights = attention_weights
            .zip(ffn_weights)
            .and_then(|(attention, ffn)| attention.checked_add(ffn))
            .and_then(|per_layer| per_layer.checked_mul(self.layers));
        if !fits_fp32(decoder_weights) {
            return Err(invalid(
                "model decoder projection weights overflow FP32 storage across layers",
            ));
        }
        Ok(())
    }
}

fn fits_fp32(elements: Option<usize>) -> bool {
    elements
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .is_some_and(|bytes| bytes <= isize::MAX as usize)
}

fn invalid(reason: impl Into<String>) -> ConfigValidationError {
    ConfigValidationError::Invalid(reason.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::config::config_to_json;

    impl Config for AttentionConfig {}

    #[test]
    fn smoke_defaults_round_trip_as_burn_json() {
        let config = RunConfig::default();
        config.validate().unwrap();
        let json = config_to_json(&config);
        let loaded = RunConfig::load_binary(json.as_bytes()).unwrap();
        assert_eq!(loaded, config);
        assert_eq!(config_to_json(&loaded), json);
    }

    #[test]
    fn rejects_invalid_model_and_position_geometry() {
        let baseline = RunConfig::default();
        let mut config = baseline.clone();
        config.model.heads = 0;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("model.heads")
        );
        config = baseline.clone();
        config.model.width = 65;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("model.width")
        );
        config = baseline.clone();
        config.model.kv_heads = 2;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("model.kv_heads")
        );
        config = baseline.clone();
        config.model.width = 60;
        config.model.head_dim = 15;
        config.model.rotary_dim = 15;
        assert!(config.validate().unwrap_err().to_string().contains("RoPE"));
        config = baseline.clone();
        config.model.rotary_base = f32::INFINITY;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("model.rotary_base")
        );
        config = baseline;
        config.model.max_positions = usize::MAX;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("rotary positions")
        );
    }

    #[test]
    fn rejects_overflowing_decoder_weights_and_rotary_values() {
        let mut config = RunConfig::default();
        config.model.layers = usize::MAX;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("decoder projection weights")
        );

        config = RunConfig::default();
        for base in [f32::from_bits(1), 1.0e-43] {
            config.model.rotary_base = base;
            assert!(
                config
                    .validate()
                    .unwrap_err()
                    .to_string()
                    .contains("non-finite FP32")
            );
        }
        config.model.width = 8;
        config.model.head_dim = 2;
        config.model.rotary_dim = 2;
        config.validate().unwrap();
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn rejects_overflowing_exact_scores_ffn_activations_and_logits() {
        let baseline = RunConfig::default();
        let mut config = baseline.clone();
        config.attention = AttentionConfig::Exact {};
        config.execution.reference_budget_bytes = None;
        config.model.max_positions = 1 << 31;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("exact attention score shape")
        );

        config = baseline.clone();
        config.model.max_positions = 1 << 30;
        config.model.ffn_width = 1 << 32;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("feed-forward activations")
        );

        config = baseline;
        config.model.max_positions = 1 << 30;
        config.model.vocab_size = 1 << 32;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("output logits")
        );
    }

    #[test]
    fn validates_reference_budgets_for_each_mode() {
        let mut config = RunConfig::default();
        for (attention, minimum) in [
            (config.attention, 1_722_408),
            (
                AttentionConfig::RacePaperRatio {
                    semantics_version: 1,
                    tables: 3,
                    planes_per_table: 3,
                    beta: PaperBeta::Learned {},
                },
                1_722_432,
            ),
            (
                AttentionConfig::RaceRepoBucketMean {
                    semantics_version: 1,
                    tables: 3,
                    planes_per_table: 3,
                },
                2_096_168,
            ),
        ] {
            config.attention = attention;
            config.execution.reference_budget_bytes = Some(minimum);
            config.validate().unwrap();
            config.execution.reference_budget_bytes = Some(minimum - 1);
            assert!(matches!(
                config.validate(),
                Err(ConfigValidationError::Reference(ReferenceInputError::BudgetExceeded {
                    estimated_bytes, budget_bytes,
                })) if estimated_bytes == minimum && budget_bytes == minimum - 1
            ));
        }
        config.execution.reference_budget_bytes = None;
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("reference_budget_bytes")
        );
        config.attention = AttentionConfig::Exact {};
        config.validate().unwrap();
        config.execution.reference_budget_bytes = Some(1);
        assert!(
            config
                .validate()
                .unwrap_err()
                .to_string()
                .contains("reference_budget_bytes")
        );
    }

    #[test]
    fn rejects_unknown_json_fields_tags_and_mismatched_mode_options() {
        for json in [
            r#"{"mode":"exact","tables":3}"#,
            r#"{"mode":"race_repo_bucket_mean","semantics_version":1,"tables":3,"planes_per_table":3,"beta":{"kind":"learned"}}"#,
            r#"{"mode":"race_paper_ratio","semantics_version":1,"tables":3,"planes_per_table":3,"beta":{"kind":"fixed","value":2.0}}"#,
            r#"{"mode":"unsupported"}"#,
        ] {
            assert!(
                AttentionConfig::load_binary(json.as_bytes()).is_err(),
                "{json}"
            );
        }
        let mut config = config_to_json(&RunConfig::default());
        config.insert_str(1, "\"unexpected\": true,");
        assert!(RunConfig::load_binary(config.as_bytes()).is_err());
    }

    #[test]
    fn rejects_unsupported_semantics_and_unrepresentable_sketch() {
        let mut config = RunConfig::default();
        for (version, tables, bits) in [(2, 3, 3), (1, 0, 3), (1, 3, 0)] {
            config.attention = AttentionConfig::RaceRepoBucketMean {
                semantics_version: version,
                tables,
                planes_per_table: bits,
            };
            assert!(matches!(
                config.validate(),
                Err(ConfigValidationError::Invalid(_))
            ));
        }
        config.attention = AttentionConfig::RaceRepoBucketMean {
            semantics_version: 1,
            tables: 3,
            planes_per_table: usize::BITS as usize,
        };
        assert!(matches!(
            config.validate(),
            Err(ConfigValidationError::Reference(
                ReferenceInputError::SizeOverflow
            ))
        ));
    }
}
