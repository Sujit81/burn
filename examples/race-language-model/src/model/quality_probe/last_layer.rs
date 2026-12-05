//! Row-local final-layer replay through the ordinary decoder suffix.

use super::*;

/// One frozen final layer, with head-major FP32 query, key, value and context rows.
pub struct LastLayerCapture {
    pub layer: usize,
    pub shape: [usize; 3],
    pub projected: ProjectedLayer,
}

/// Queried FP32 vocabulary rows in the registered query order.
pub struct LastLayerLogits {
    pub vocab_size: usize,
    pub native: Vec<f32>,
    pub substituted: [Vec<f32>; 4],
}

struct Replay<'a> {
    model: &'a Decoder,
    inputs: Tensor<2, Int>,
    validity: &'a Tensor<2, Bool>,
    start_position: usize,
    query_rows: &'a [usize],
    picks: Tensor<1, Int>,
    shape: [usize; 3],
    layer: usize,
}

impl Replay<'_> {
    fn forward(
        &self,
        replacement: Option<&Tensor<4>>,
        mut capture: Option<&mut Option<(ProjectedQkv, Tensor<4>)>>,
    ) -> Result<Vec<f32>, Box<dyn Error>> {
        let visibility = Visibility::new(Some(self.validity), false);
        let hidden = self.model.encode_layers(
            self.inputs.clone(),
            RotaryPositions::Uniform(self.start_position),
            &visibility,
            |index, attention, projected| {
                let saved = (index == self.layer && capture.is_some()).then(|| ProjectedQkv {
                    query: projected.query.clone(),
                    key: projected.key.clone(),
                    value: projected.value.clone(),
                });
                let mut context = attention.context(
                    projected,
                    &visibility,
                    None,
                    CacheReadout::Composed,
                    &mut |_, _| {},
                )?;
                if let Some(saved) = saved
                    && let Some(slot) = capture.as_deref_mut()
                {
                    *slot = Some((saved, context.clone()));
                }
                if index == self.layer
                    && let Some(replacement) = replacement
                {
                    let [heads, _, width] = self.shape;
                    for (offset, &position) in self.query_rows.iter().enumerate() {
                        context = context.slice_assign(
                            [0..1, 0..heads, position..position + 1, 0..width],
                            replacement.clone().narrow(2, offset, 1),
                        );
                    }
                }
                Ok(context)
            },
        )?;
        self.selected(visibility.zero_rows(self.model.project_logits(hidden)))
    }

    fn selected(&self, logits: Tensor<3>) -> Result<Vec<f32>, Box<dyn Error>> {
        values(logits.select(1, self.picks.clone()))
    }

    fn replacement(&self, rows: Vec<f32>) -> Tensor<4> {
        let [heads, _, width] = self.shape;
        Tensor::from_data(
            TensorData::new(rows, [1, heads, self.query_rows.len(), width]),
            &self.model.device(),
        )
    }
}

fn context_rows(
    context: &[f32],
    [heads, positions, width]: [usize; 3],
    queries: &[usize],
) -> Vec<f32> {
    let mut selected = Vec::new();
    for head in 0..heads {
        for &query in queries {
            let begin = (head * positions + query) * width;
            selected.extend_from_slice(&context[begin..begin + width]);
        }
    }
    selected
}

/// Capture the ordinary final layer and replay four counterfactual contexts.
///
/// The caller supplies verified full-valid batch-one token IDs. Replacement layouts are
/// `[heads, queried_rows, head_dim]` in the supplied strictly increasing query order. Only
/// those rows of the final layer's attention context change. Each replay uses the complete
/// ordinary FP32 residual, FFN, final norm and vocabulary projection before gathering logits.
pub fn replay_last_layer(
    model: &Decoder,
    inputs: Tensor<2, Int>,
    validity: &Tensor<2, Bool>,
    start_position: usize,
    query_rows: &[usize],
    replace: impl FnOnce(&LastLayerCapture) -> Result<[Vec<f32>; 4], Box<dyn Error>>,
) -> Result<LastLayerLogits, Box<dyn Error>> {
    let [batch, heads, positions, width] =
        model.check_forward(&inputs, Some(validity), start_position)?;
    if batch != 1
        || model.device().is_autodiff()
        || !validity.clone().all().try_into_scalar::<bool>()?
    {
        return Err(
            "final-layer replay requires batch-one plain Flex and entirely valid input".into(),
        );
    }
    if !matches!(
        model.run_config().attention,
        AttentionConfig::RacePaperRatio {
            tables: 3,
            planes_per_table: 3,
            beta: PaperBeta::Learned {},
            ..
        }
    ) {
        return Err("final-layer replay requires a learned PaperRatio P3/L3 source".into());
    }
    if query_rows.is_empty()
        || query_rows.windows(2).any(|pair| pair[0] >= pair[1])
        || query_rows.last().is_some_and(|&row| row >= positions)
    {
        return Err("final-layer replay requires sorted, distinct in-range query rows".into());
    }
    model.layers[0].attention.check_size(
        [batch, heads, positions, width],
        CacheReadout::Composed,
        true,
        false,
    )?;
    let picks = query_rows
        .iter()
        .copied()
        .map(i64::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let picks = Tensor::from_data(
        TensorData::new(picks, [query_rows.len()]),
        (&model.device(), DType::I64),
    );
    let replay = Replay {
        model,
        inputs,
        validity,
        start_position,
        query_rows,
        picks,
        shape: [heads, positions, width],
        layer: model.layers.len() - 1,
    };

    let mut capture = None;
    let native = replay.forward(None, Some(&mut capture))?;
    let ordinary =
        replay.selected(model.forward(replay.inputs.clone(), Some(validity), start_position)?)?;
    let equals_ordinary = |actual: &[f32]| {
        actual.len() == ordinary.len()
            && actual
                .iter()
                .zip(&ordinary)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    };
    if !equals_ordinary(&native) {
        return Err(
            "final-layer native replay logits differ bitwise from ordinary decoder forward".into(),
        );
    }
    let (projected, source_context) = capture.ok_or("missing frozen final-layer capture")?;
    let source_context = values(source_context)?;
    let unchanged = replay.replacement(context_rows(&source_context, replay.shape, query_rows));
    if !equals_ordinary(&replay.forward(Some(&unchanged), None)?) {
        return Err("final-layer insertion of saved context changes ordinary logits".into());
    }
    let replacement = replace(&LastLayerCapture {
        layer: replay.layer,
        shape: replay.shape,
        projected: ProjectedLayer {
            query: values(projected.query)?,
            key: values(projected.key)?,
            value: values(projected.value)?,
            source_context,
        },
    })?;
    let expected = heads
        .checked_mul(query_rows.len())
        .and_then(|n| n.checked_mul(width))
        .ok_or("replacement context shape overflow")?;
    if replacement
        .iter()
        .any(|arm| arm.len() != expected || arm.iter().any(|value| !value.is_finite()))
    {
        return Err(
            "replacement context must contain finite FP32 values with the registered shape".into(),
        );
    }
    let mut substituted = std::array::from_fn(|_| Vec::new());
    for (rows, output) in replacement.into_iter().zip(&mut substituted) {
        let tensor = replay.replacement(rows);
        *output = replay.forward(Some(&tensor), None)?;
    }
    Ok(LastLayerLogits {
        vocab_size: model.model_config().vocab_size,
        native,
        substituted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_layer_replay_checks_a_real_noop_and_changes_only_the_selected_row() {
        let config = RunConfig {
            attention: AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 3,
                planes_per_table: 3,
                beta: PaperBeta::Learned {},
            },
            ..RunConfig::default()
        };
        let device = Device::flex();
        let model = Decoder::init(&config, &device, 42, 99).unwrap();
        let validity = Tensor::from_data([[true, true, true, true, true]], &device);
        let query = [0, 2, 3];
        let run = |last| {
            replay_last_layer(
                &model,
                Tensor::from_data([[1, 3, 4, 5, last]], &device),
                &validity,
                0,
                &query,
                |capture| {
                    assert_eq!(capture.layer + 1, config.model.layers);
                    let saved =
                        context_rows(&capture.projected.source_context, capture.shape, &query);
                    let width = capture.shape[2];
                    let mut changed = saved.clone();
                    for head in changed.chunks_exact_mut(query.len() * width) {
                        head[width..2 * width].fill(23.0);
                    }
                    Ok([saved.clone(), changed, saved.clone(), saved])
                },
            )
            .unwrap()
        };
        let result = run(7);
        let changed_suffix = run(63);
        assert_eq!(result.native, changed_suffix.native);
        assert_eq!(result.substituted, changed_suffix.substituted);
        for noop in [0, 2, 3] {
            assert_eq!(result.substituted[noop], result.native);
        }
        let width = result.vocab_size;
        assert_eq!(&result.substituted[1][..width], &result.native[..width]);
        assert_ne!(
            &result.substituted[1][width..2 * width],
            &result.native[width..2 * width]
        );
        assert_eq!(
            &result.substituted[1][2 * width..],
            &result.native[2 * width..]
        );
    }
}
