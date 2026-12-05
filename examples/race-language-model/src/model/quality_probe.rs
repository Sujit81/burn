//! Batch-one FP32 activation capture for the opt-in quality campaign.

use std::error::Error;

use burn::tensor::activation::softplus;

use super::*;

mod last_layer;
mod transfer;
pub use last_layer::{LastLayerCapture, LastLayerLogits, replay_last_layer};
pub use transfer::{FrozenTransfer, TransferSchedule, TransferTrunk};

/// One layer's post-RoPE Q/K and unrotated V, with its ordinary source context.
pub struct ProjectedLayer {
    /// Row-major [heads, positions, head dimension].
    pub query: Vec<f32>,
    /// Row-major [heads, positions, head dimension].
    pub key: Vec<f32>,
    /// Row-major [heads, positions, head dimension].
    pub value: Vec<f32>,
    /// Row-major [heads, positions, head dimension].
    pub source_context: Vec<f32>,
}

/// Captured source decoder layers and shared shape.
pub struct ProjectionCapture {
    /// [heads, positions, head dimension], omitting the single batch lane.
    pub shape: [usize; 3],
    /// Layers in decoder order.
    pub layers: Vec<ProjectedLayer>,
}

/// Actual saved layer planes and the effective FP32 temperature of a learned PaperRatio model.
pub struct SketchBank {
    /// Row-major [3 tables, 3 bits, head dimension].
    pub planes: Vec<f32>,
    /// Effective positive temperature.
    pub beta: f32,
}

fn values<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>, Box<dyn Error>> {
    let data = tensor.try_into_data()?.try_to_vec::<f32>()?;
    if data.iter().any(|value| !value.is_finite()) {
        return Err("source capture contains nonfinite FP32 values".into());
    }
    Ok(data)
}

/// Capture the projected layers while advancing the ordinary plain Flex inference route.
///
/// The caller uses verified, entirely valid batch-one token IDs.
pub fn capture(
    model: &Decoder,
    inputs: Tensor<2, Int>,
    validity: &Tensor<2, Bool>,
    start_position: usize,
) -> Result<ProjectionCapture, Box<dyn Error>> {
    let [batch, heads, positions, width] =
        model.check_forward(&inputs, Some(validity), start_position)?;
    if batch != 1 || model.device().is_autodiff() {
        return Err("quality capture requires batch-one plain Flex".into());
    }
    let readout = CacheReadout::Composed;
    let strategy = &model.layers[0].attention;
    strategy.check_size([batch, heads, positions, width], readout, true, false)?;
    let visibility = Visibility::new(
        Some(validity),
        matches!(strategy, LayerAttention::Exact { .. }),
    );
    let mut captured = Vec::with_capacity(model.layers.len());
    let _ = model.encode_layers(
        inputs,
        RotaryPositions::Uniform(start_position),
        &visibility,
        |_, attention, projected| {
            let qkv = [
                projected.query.clone(),
                projected.key.clone(),
                projected.value.clone(),
            ];
            let context =
                attention.context(projected, &visibility, None, readout, &mut |_, _| {})?;
            captured.push((qkv, context.clone()));
            Ok(context)
        },
    )?;
    let layers = captured
        .into_iter()
        .map(|([query, key, value], context)| {
            Ok(ProjectedLayer {
                query: values(query)?,
                key: values(key)?,
                value: values(value)?,
                source_context: values(context)?,
            })
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    Ok(ProjectionCapture {
        shape: [heads, positions, width],
        layers,
    })
}

/// Read each learned P3/L3 layer's saved sketch. Exact callers supply an explicit verified donor.
pub fn sketch_banks(model: &Decoder) -> Result<Vec<SketchBank>, Box<dyn Error>> {
    model
        .layers
        .iter()
        .map(|layer| {
            let LayerAttention::PaperRatio {
                planes,
                theta: Some(theta),
                ..
            } = &layer.attention
            else {
                return Err("quality probe requires learned PaperRatio donor layers".into());
            };
            let planes = planes.val();
            if planes.dims() != [3, 3, model.model_config().head_dim] {
                return Err(
                    "quality probe requires three tables and three planes per table".into(),
                );
            }
            let beta = values(softplus(theta.val(), 1.0))?[0];
            if beta <= 0.0 {
                return Err("quality probe requires a positive finite temperature".into());
            }
            Ok(SketchBank {
                planes: values(planes)?,
                beta,
            })
        })
        .collect()
}
