//! Native Exact-to-RACE initialization with verified tensor and projection mapping.

use burn::{
    module::Module,
    serde::Serialize,
    store::ModuleRecord,
    tensor::{DType, Device, Tensor, TensorData},
};
use burn_pack::{Reader, Tensor as PackedTensor, Writer};
use std::{
    collections::{HashMap, HashSet},
    error::Error,
    path::Path,
};

use crate::{
    artifact::{ModelInitialization, load_model_bundle, save_initialized_model_bundle},
    config::{AttentionConfig, PaperBeta, RunConfig},
    data::sha256,
    inference::InferenceMode,
    model::Decoder,
};

/// A native tensor copied without changing shape, dtype or layout.
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct TensorMapping {
    pub path: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub layout: &'static str,
}

impl TensorMapping {
    fn from_tensor(tensor: &PackedTensor) -> Self {
        Self {
            path: tensor.name.clone(),
            dtype: "f32",
            shape: tensor.shape.as_slice().to_vec(),
            layout: "row_major",
        }
    }
}

/// A RACE-only parameter kept from the seeded target initialization.
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct InitializedTensor {
    #[serde(flatten)]
    pub tensor: TensorMapping,
    pub role: &'static str,
}

/// Actual shared projection comparison before invoking the attention context.
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct ProjectionProbe {
    pub layers: usize,
    pub tokens: usize,
    pub start_position: usize,
    pub qkv_shape: [usize; 4],
    pub output_shape: [usize; 3],
    pub bitwise_equal: bool,
}

/// Provenance, mapping and validation for one published initialization.
#[derive(Debug, Serialize)]
#[serde(crate = "burn::serde")]
pub struct TransferReport {
    pub mode: InferenceMode,
    pub attention: AttentionConfig,
    pub manifest_sha256: String,
    pub tokenizer_sha256: String,
    pub initialization: ModelInitialization,
    pub mapped_tensors: Vec<TensorMapping>,
    pub initialized_tensors: Vec<InitializedTensor>,
    pub projection_probe: ProjectionProbe,
}

/// Initialize a RACE model-only export from a compatible native Exact export.
///
/// The complete common parameter set is copied by name with fresh target IDs.
/// RACE-only state is kept from the local initialization. The source tokenizer bytes are
/// preserved and the model bundle records the verified source export identities.
pub fn init_from_exact(
    source_directory: &Path,
    config: &RunConfig,
    output: &Path,
    plane_seed: u64,
) -> Result<TransferReport, Box<dyn Error>> {
    config.validate()?;
    if matches!(config.attention, AttentionConfig::Exact {}) {
        return Err("initialization target must use a RACE attention profile".into());
    }
    let source = load_model_bundle(source_directory)?;
    if !matches!(source.manifest.attention, AttentionConfig::Exact {}) {
        return Err("initialization source must be an Exact model-only export".into());
    }
    if source.manifest.model != config.model {
        return Err("initialization requires identical source and target model topology, positions and vocabulary".into());
    }

    // All common target weights are replaced. Only the plane seed affects the new weights.
    let target = Decoder::init(config, &Device::flex(), 0, plane_seed)?;
    let transfer = map_tensors(&source.decoder, target)?;
    let projection_probe = verify_projections(&source.decoder, &transfer.model)?;
    let initialization = ModelInitialization::FromExact {
        source_manifest_sha256: source.manifest_sha256,
        source_model_sha256: source.manifest.model_record.sha256,
        plane_seed,
    };
    let manifest = save_initialized_model_bundle(
        output,
        &transfer.model,
        &source.tokenizer_bytes,
        initialization.clone(),
    )?;
    let bytes = std::fs::read(&manifest).map_err(|error| {
        format!(
            "cannot read initialization manifest '{}': {error}",
            manifest.display()
        )
    })?;
    Ok(TransferReport {
        mode: config.attention.into(),
        attention: config.attention,
        manifest_sha256: sha256(&bytes),
        tokenizer_sha256: source.manifest.tokenizer.artifact.sha256,
        initialization,
        mapped_tensors: transfer.mapped,
        initialized_tensors: transfer.initialized,
        projection_probe,
    })
}

struct MappedModel {
    model: Decoder,
    mapped: Vec<TensorMapping>,
    initialized: Vec<InitializedTensor>,
}

fn model_tensors(model: &Decoder) -> Result<Vec<PackedTensor>, Box<dyn Error>> {
    Ok(Reader::from_bytes(model.clone().into_record().into_bytes()?)?.into_tensors()?)
}

fn map_tensors(source: &Decoder, target: Decoder) -> Result<MappedModel, Box<dyn Error>> {
    let source_tensors = model_tensors(source)?;
    let source_ids: HashSet<_> = source_tensors
        .iter()
        .filter_map(|tensor| tensor.param_id)
        .collect();
    let mut common: HashMap<_, _> = source_tensors
        .into_iter()
        .map(|tensor| (tensor.name.clone(), tensor))
        .collect();
    let mut complete = Vec::new();
    let mut target_ids = HashSet::new();
    let mut mapped = Vec::new();
    let mut initialized = Vec::new();
    let mut planes = 0;
    let mut thetas = 0;
    let learned = matches!(
        target.run_config().attention,
        AttentionConfig::RacePaperRatio {
            beta: PaperBeta::Learned {},
            ..
        }
    );
    for tensor in model_tensors(&target)? {
        if tensor.dtype != DType::F32 {
            return Err(format!("target tensor {:?} is not FP32", tensor.name).into());
        }
        if !tensor
            .param_id
            .is_some_and(|id| !source_ids.contains(&id) && target_ids.insert(id))
        {
            return Err(format!(
                "target tensor {:?} has a missing or non-fresh parameter identity",
                tensor.name
            )
            .into());
        }
        if let Some(source_tensor) = common.remove(&tensor.name) {
            if source_tensor.dtype != DType::F32 || source_tensor.shape != tensor.shape {
                return Err(format!(
                    "source tensor {:?} does not match target FP32 shape",
                    source_tensor.name
                )
                .into());
            }
            mapped.push(TensorMapping::from_tensor(&tensor));
            complete.push(PackedTensor::new(
                tensor.name,
                tensor.dtype,
                tensor.shape,
                tensor.param_id,
                source_tensor.into_bytes()?,
            ));
        } else {
            let role = if tensor.name.ends_with(".attention.PaperRatio.planes")
                || tensor.name.ends_with(".attention.RepoBucketMean.planes")
            {
                planes += 1;
                "frozen_planes"
            } else if learned && tensor.name.ends_with(".attention.PaperRatio.theta") {
                thetas += 1;
                "learned_theta"
            } else {
                return Err(format!("common source parameter {:?} is missing", tensor.name).into());
            };
            initialized.push(InitializedTensor {
                tensor: TensorMapping::from_tensor(&tensor),
                role,
            });
            complete.push(tensor);
        }
    }
    if !common.is_empty() {
        let mut unused: Vec<_> = common.keys().collect();
        unused.sort_unstable();
        return Err(format!("source parameters have no common target mapping: {unused:?}").into());
    }
    let layers = target.run_config().model.layers;
    if planes != layers || thetas != if learned { layers } else { 0 } {
        return Err("target mode-specific parameter set is incomplete".into());
    }
    let record = ModuleRecord::from_bytes(Writer::new(complete).into_bytes()?)?;
    let model = target.try_load_record(record)?;
    Ok(MappedModel {
        model,
        mapped,
        initialized,
    })
}

fn verify_projections(
    source: &Decoder,
    target: &Decoder,
) -> Result<ProjectionProbe, Box<dyn Error>> {
    let model = &target.run_config().model;
    let tokens = model.max_positions.min(3);
    let start_position = (model.max_positions - tokens).min(2);
    let qkv_shape = [1, model.heads, tokens, model.head_dim];
    let output_shape = [1, tokens, model.width];
    let values: Vec<f32> = (0..tokens * model.width)
        .map(|index| ((index % 13) as f32 - 6.0) * 0.125)
        .collect();
    let input = Tensor::from_data(
        TensorData::new(values, output_shape),
        (&target.device(), DType::F32),
    );
    for layer in 0..model.layers {
        let expected = source.transfer_projections(layer, input.clone(), start_position)?;
        let actual = target.transfer_projections(layer, input.clone(), start_position)?;
        let shapes = [
            qkv_shape.as_slice(),
            qkv_shape.as_slice(),
            qkv_shape.as_slice(),
            output_shape.as_slice(),
        ];
        for ((projection, shape), (expected, actual)) in ["Q", "K", "V", "O"]
            .into_iter()
            .zip(shapes)
            .zip(expected.iter().zip(&actual))
        {
            if actual.dtype() != DType::F32
                || expected.dtype() != DType::F32
                || expected.shape().as_slice() != shape
                || actual.shape() != expected.shape()
                || actual.as_bytes() != expected.as_bytes()
            {
                return Err(format!(
                    "layer {layer} {projection} projection differs from the Exact source"
                )
                .into());
            }
            if expected
                .as_slice::<f32>()?
                .iter()
                .any(|value| !value.is_finite())
            {
                return Err(format!(
                    "layer {layer} {projection} projection contains non-finite values"
                )
                .into());
            }
        }
    }
    Ok(ProjectionProbe {
        layers: model.layers,
        tokens,
        start_position,
        qkv_shape,
        output_shape,
        bitwise_equal: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{artifact::save_model_bundle, config::ModelConfig};
    use burn::module::{ModuleMapper, Param};
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    const TOKENIZER: &[u8] = include_bytes!("../fixtures/tokenizer.json");
    const PROFILES: [AttentionConfig; 3] = [
        AttentionConfig::RacePaperRatio {
            semantics_version: 1,
            tables: 2,
            planes_per_table: 2,
            beta: PaperBeta::Fixed {},
        },
        AttentionConfig::RacePaperRatio {
            semantics_version: 1,
            tables: 2,
            planes_per_table: 2,
            beta: PaperBeta::Learned {},
        },
        AttentionConfig::RaceRepoBucketMean {
            semantics_version: 1,
            tables: 2,
            planes_per_table: 2,
        },
    ];

    struct Scratch(PathBuf);

    impl Scratch {
        fn create() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let index = NEXT.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("race-d04-{}-{index}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("cannot create fixture directory: {error}"),
                }
            }
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn config(attention: AttentionConfig) -> RunConfig {
        let mut config = RunConfig {
            attention,
            model: ModelConfig {
                width: 8,
                heads: 2,
                kv_heads: 2,
                head_dim: 4,
                layers: 2,
                ffn_width: 13,
                vocab_size: 64,
                max_positions: 8,
                rotary_dim: 4,
                rotary_base: 10_000.0,
            },
            ..RunConfig::default()
        };
        if matches!(attention, AttentionConfig::Exact {}) {
            config.execution.reference_budget_bytes = None;
        }
        config
    }

    fn named_tensors(model: &Decoder) -> HashMap<String, PackedTensor> {
        model_tensors(model)
            .unwrap()
            .into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect()
    }

    #[test]
    fn all_race_targets_keep_native_orientation_fresh_ids_and_seeded_state() {
        let scratch = Scratch::create();
        let exact =
            Decoder::init(&config(AttentionConfig::Exact {}), &Device::flex(), 53, 0).unwrap();
        let source = scratch.0.join("exact");
        save_model_bundle(&source, &exact, TOKENIZER).unwrap();
        let exact_tensors = named_tensors(&exact);
        assert_eq!(exact_tensors.len(), 19);
        let exact_ids: HashSet<_> = exact_tensors
            .values()
            .map(|tensor| tensor.param_id)
            .collect();
        for (index, attention) in PROFILES.into_iter().enumerate() {
            let target_config = config(attention);
            let expected = Decoder::init(&target_config, &Device::flex(), 999, 85).unwrap();
            let expected = named_tensors(&expected);
            let output = scratch.0.join(format!("target-{index}"));
            let report = init_from_exact(&source, &target_config, &output, 85).unwrap();
            let loaded = load_model_bundle(&output).unwrap();
            assert_eq!(loaded.manifest.schema_version, 2);
            assert_eq!(loaded.manifest.initialization, Some(report.initialization));
            assert_eq!(loaded.tokenizer_bytes, TOKENIZER);
            assert_eq!(report.mapped_tensors.len(), 19);
            assert_eq!(report.projection_probe.qkv_shape, [1, 2, 3, 4]);
            assert_eq!(report.projection_probe.output_shape, [1, 3, 8]);
            assert_eq!(report.projection_probe.start_position, 2);
            assert_eq!(report.projection_probe.layers, 2);
            assert!(report.projection_probe.bitwise_equal);
            let transferred = named_tensors(&loaded.decoder);
            for (path, tensor) in &transferred {
                assert!(!exact_ids.contains(&tensor.param_id));
                let original = exact_tensors.get(path).unwrap_or(&expected[path]);
                assert_eq!(tensor.shape, original.shape);
                assert_eq!(
                    &*tensor.to_bytes().unwrap(),
                    &*original.to_bytes().unwrap(),
                    "{path}"
                );
                if path.ends_with(".theta") {
                    assert_eq!(&*tensor.to_bytes().unwrap(), &0.541_324_85f32.to_le_bytes());
                }
            }
            let expected_roles: &[&str] = if index == 1 {
                &[
                    "frozen_planes",
                    "learned_theta",
                    "frozen_planes",
                    "learned_theta",
                ]
            } else {
                &["frozen_planes", "frozen_planes"]
            };
            assert_eq!(
                report
                    .initialized_tensors
                    .iter()
                    .map(|tensor| tensor.role)
                    .collect::<Vec<_>>(),
                expected_roles
            );
        }
    }

    #[test]
    fn projection_probe_detects_a_square_weight_transpose() {
        struct TransposeSquareWeights;
        impl ModuleMapper for TransposeSquareWeights {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                if param.lazy_shape().as_slice() == [8, 8] {
                    return param.map(|tensor| tensor.swap_dims(0, 1));
                }
                param
            }
        }

        let source =
            Decoder::init(&config(AttentionConfig::Exact {}), &Device::flex(), 53, 0).unwrap();
        let target = Decoder::init(&config(PROFILES[0]), &Device::flex(), 0, 85).unwrap();
        let target = map_tensors(&source, target).unwrap().model;
        assert!(verify_projections(&source, &target).is_ok());
        let transposed = target.map(&mut TransposeSquareWeights);
        let error = verify_projections(&source, &transposed)
            .unwrap_err()
            .to_string();
        assert!(error.contains("layer 0 Q projection"), "{error}");
    }

    #[test]
    fn projection_probe_rejects_identical_nonfinite_outputs() {
        struct PoisonedSquareWeight(bool);
        impl ModuleMapper for PoisonedSquareWeight {
            fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
                if !self.0 && param.lazy_shape().as_slice() == [8, 8] {
                    self.0 = true;
                    return param
                        .map(|weight| Tensor::full(weight.shape(), f32::NAN, &weight.device()));
                }
                param
            }
        }

        let scratch = Scratch::create();
        let source = scratch.0.join("exact");
        let output = scratch.0.join("target");
        let exact = Decoder::init(&config(AttentionConfig::Exact {}), &Device::flex(), 53, 0)
            .unwrap()
            .map(&mut PoisonedSquareWeight(false));
        save_model_bundle(&source, &exact, TOKENIZER).unwrap();
        let error = init_from_exact(&source, &config(PROFILES[0]), &output, 85)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("layer 0 Q projection contains non-finite values"),
            "{error}"
        );
        assert!(!output.exists());
    }

    #[test]
    fn transfer_enforces_compatible_modes_and_topology_and_provenance() {
        let scratch = Scratch::create();
        let source = scratch.0.join("exact");
        let output = scratch.0.join("target");
        let absent = scratch.0.join("absent");
        let exact_config = config(AttentionConfig::Exact {});
        let exact = Decoder::init(&exact_config, &Device::flex(), 53, 0).unwrap();
        save_model_bundle(&source, &exact, TOKENIZER).unwrap();
        let source_manifest = fs::read(source.join("manifest.json")).unwrap();
        let target = config(PROFILES[1]);
        let mut wrong_positions = target.clone();
        wrong_positions.model.rotary_base = 2500.0;
        for (config, expected) in [
            (&exact_config, "target must use a RACE"),
            (&wrong_positions, "identical source and target"),
        ] {
            let error = init_from_exact(&source, config, &absent, 85)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{error}");
        }
        assert!(!absent.exists());

        init_from_exact(&source, &target, &output, 85).unwrap();
        let bytes = fs::read(output.join("manifest.json")).unwrap();
        let error = init_from_exact(&output, &target, &absent, 85)
            .unwrap_err()
            .to_string();
        assert!(error.contains("source must be an Exact"));
        assert!(init_from_exact(&source, &target, &output, 86).is_err());
        assert_eq!(fs::read(output.join("manifest.json")).unwrap(), bytes);
        assert_eq!(
            fs::read(source.join("manifest.json")).unwrap(),
            source_manifest
        );

        let mut manifest: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        manifest["initialization"]["plane_seed"] = serde_json::json!(86);
        fs::write(
            output.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let error = load_model_bundle(&output).unwrap_err().to_string();
        assert!(error.contains("initialization provenance digest"));
        manifest.as_object_mut().unwrap().remove("initialization");
        fs::write(
            output.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert!(
            load_model_bundle(&output)
                .unwrap_err()
                .to_string()
                .contains("schema_version")
        );
        manifest["schema_version"] = serde_json::json!(1);
        fs::write(
            output.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert!(
            load_model_bundle(&output)
                .unwrap_err()
                .to_string()
                .contains("burnpack role")
        );

        fs::write(source.join("model.bpk"), b"corrupt").unwrap();
        let error = init_from_exact(&source, &target, &absent, 85)
            .unwrap_err()
            .to_string();
        assert!(error.contains("checksum mismatch"));
        assert!(!absent.exists());
    }
}
