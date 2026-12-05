//! Reciprocal attention selection over two frozen recipients for the quality campaign.

use super::*;

/// One frozen recipient's projections, decoder blocks and vocabulary.
#[derive(Clone, Copy, Debug)]
pub enum TransferTrunk {
    /// Recipient trained with ordinary Exact attention.
    Exact,
    /// Recipient trained with learned PaperRatio attention.
    Paper,
}

/// Which archived attention implementation each of the two recipient layers uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, burn::serde::Deserialize, burn::serde::Serialize)]
#[serde(crate = "burn::serde")]
pub enum TransferSchedule {
    /// Both layers use Exact.
    EE,
    /// The first layer uses Exact, then the second uses PaperRatio.
    EP,
    /// The first layer uses PaperRatio, then the second uses Exact.
    PE,
    /// Both layers use PaperRatio.
    PP,
}

impl TransferSchedule {
    /// Registered order of schedules for the reciprocal transfer diagnostic.
    pub const ALL: [Self; 4] = [Self::EE, Self::EP, Self::PE, Self::PP];

    /// Wire key used for this schedule.
    pub fn name(self) -> &'static str {
        match self {
            Self::EE => "EE",
            Self::EP => "EP",
            Self::PE => "PE",
            Self::PP => "PP",
        }
    }

    fn operators(self) -> [TransferTrunk; 2] {
        use TransferTrunk::*;
        match self {
            Self::EE => [Exact, Exact],
            Self::EP => [Exact, Paper],
            Self::PE => [Paper, Exact],
            Self::PP => [Paper, Paper],
        }
    }
}

/// A checked same-device pair with matched two-layer geometry.
pub struct FrozenTransfer<'a> {
    exact: &'a Decoder,
    paper: &'a Decoder,
}

impl<'a> FrozenTransfer<'a> {
    /// Admit one Exact decoder and one learned P3/L3 decoder with matched geometry.
    pub fn new(exact: &'a Decoder, paper: &'a Decoder) -> Result<Self, Box<dyn Error>> {
        if exact.model_config() != paper.model_config() || exact.model_config().layers != 2 {
            return Err(
                "frozen transfer requires matching two-layer decoder configurations".into(),
            );
        }
        let (exact_device, paper_device) = (exact.device(), paper.device());
        if exact_device != paper_device || exact_device.is_autodiff() || paper_device.is_autodiff()
        {
            return Err("frozen transfer requires same-device plain FP32 Flex models".into());
        }
        check_model_device(&exact_device, exact.model_config())?;
        check_model_device(&paper_device, paper.model_config())?;
        if !matches!(exact.run_config().attention, AttentionConfig::Exact {})
            || !matches!(
                paper.run_config().attention,
                AttentionConfig::RacePaperRatio {
                    semantics_version: 1,
                    tables: 3,
                    planes_per_table: 3,
                    beta: PaperBeta::Learned {},
                }
            )
        {
            return Err(
                "frozen transfer requires Exact and learned P3/L3 models in that order".into(),
            );
        }
        Ok(Self { exact, paper })
    }

    fn model(&self, trunk: TransferTrunk) -> &Decoder {
        match trunk {
            TransferTrunk::Exact => self.exact,
            TransferTrunk::Paper => self.paper,
        }
    }

    /// Recompute one complete batch-one sequence through the selected frozen trunk.
    ///
    /// Supply verified token IDs in the shared vocabulary, including every padded ID.
    /// Visibility and the absolute RoPE offset retain the ordinary decoder semantics.
    pub fn logits(
        &self,
        trunk: TransferTrunk,
        schedule: TransferSchedule,
        tokens: Tensor<2, Int>,
        validity: &Tensor<2, Bool>,
        start_position: usize,
    ) -> Result<Tensor<3>, Box<dyn Error>> {
        let recipient = self.model(trunk);
        let dims = recipient.check_forward(&tokens, Some(validity), start_position)?;
        if dims[0] != 1 {
            return Err("frozen transfer requires one sequence per call".into());
        }
        let operators = schedule.operators().map(|operator| self.model(operator));
        let attention =
            std::array::from_fn::<_, 2, _>(|index| &operators[index].layers[index].attention);
        let readout = CacheReadout::Composed;
        for operator in attention {
            operator.check_size(dims, readout, true, false)?;
        }
        let visibility = Visibility::new(Some(validity), schedule != TransferSchedule::PP);
        let hidden = recipient.encode_layers(
            tokens,
            RotaryPositions::Uniform(start_position),
            &visibility,
            |index, _, projected| {
                attention[index].context(projected, &visibility, None, readout, &mut |_, _| {})
            },
        )?;
        Ok(visibility.zero_rows(recipient.project_logits(hidden)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(paper_seed: u64) -> (Decoder, Decoder) {
        let mut exact = RunConfig {
            attention: AttentionConfig::Exact {},
            ..RunConfig::default()
        };
        exact.execution.reference_budget_bytes = None;
        let paper = RunConfig {
            attention: AttentionConfig::RacePaperRatio {
                semantics_version: 1,
                tables: 3,
                planes_per_table: 3,
                beta: PaperBeta::Learned {},
            },
            ..RunConfig::default()
        };
        let device = Device::flex();
        (
            Decoder::init(&exact, &device, 42, 99).unwrap(),
            Decoder::init(&paper, &device, paper_seed, 99).unwrap(),
        )
    }

    fn bits(tensor: Tensor<3>) -> Vec<u32> {
        values(tensor)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    #[test]
    fn reciprocal_schedules_recompute_both_layers_and_preserve_native_and_common_init_logits() {
        let (exact, paper) = pair(42);
        let device = exact.device();
        let transfer = FrozenTransfer::new(&exact, &paper).unwrap();
        let mask = Tensor::from_data([[true, false, true, true, true]], &device);
        let explicit = |first: &LayerAttention, second: &LayerAttention| {
            let visibility = Visibility::new(Some(&mask), true);
            let tokens = Tensor::from_data([[1, 23, 4, 5, 7]], &device);
            let mut next_query = None;
            let hidden = exact
                .encode_layers(
                    tokens,
                    RotaryPositions::Uniform(11),
                    &visibility,
                    |layer, _, projected| {
                        let operator = if layer == 0 {
                            first
                        } else {
                            next_query = Some(projected.query.clone());
                            second
                        };
                        operator.context(
                            projected,
                            &visibility,
                            None,
                            CacheReadout::Composed,
                            &mut |_, _| {},
                        )
                    },
                )
                .unwrap();
            (
                bits(visibility.zero_rows(exact.project_logits(hidden))),
                values(next_query.unwrap()).unwrap(),
            )
        };
        let run = |last| {
            let tokens = Tensor::from_data([[1, 23, 4, 5, last]], &device);
            let scores = [TransferTrunk::Exact, TransferTrunk::Paper].map(|trunk| {
                TransferSchedule::ALL.map(|schedule| {
                    bits(
                        transfer
                            .logits(trunk, schedule, tokens.clone(), &mask, 11)
                            .unwrap(),
                    )
                })
            });
            assert_eq!(
                scores[0][0],
                bits(exact.forward(tokens.clone(), Some(&mask), 11).unwrap())
            );
            assert_eq!(
                scores[1][3],
                bits(paper.forward(tokens, Some(&mask), 11).unwrap())
            );
            assert_eq!(scores[0], scores[1]);
            scores[0].clone()
        };
        let before = run(7);
        let after = run(8);
        let vocab = exact.model_config().vocab_size;
        for (before, after) in before.iter().zip(&after) {
            assert_eq!(&before[..4 * vocab], &after[..4 * vocab]);
            assert!(before[vocab..2 * vocab].iter().all(|&bits| bits == 0));
        }
        // Changing only the first operator changes the downstream Exact layer.
        assert_ne!(
            &before[0][3 * vocab..4 * vocab],
            &before[2][3 * vocab..4 * vocab]
        );
        // Changing only the second operator has its own distinct effect.
        assert_ne!(
            &before[0][3 * vocab..4 * vocab],
            &before[1][3 * vocab..4 * vocab]
        );
        assert_ne!(
            &before[1][3 * vocab..4 * vocab],
            &before[2][3 * vocab..4 * vocab]
        );
        let (ee, exact_next_query) =
            explicit(&exact.layers[0].attention, &exact.layers[1].attention);
        let (ep, late_swap_next_query) =
            explicit(&exact.layers[0].attention, &paper.layers[1].attention);
        let (pe, early_swap_next_query) =
            explicit(&paper.layers[0].attention, &exact.layers[1].attention);
        assert_eq!(before[0], ee);
        assert_eq!(before[1], ep);
        assert_eq!(before[2], pe);
        assert_eq!(exact_next_query, late_swap_next_query);
        assert_ne!(exact_next_query, early_swap_next_query);
    }

    #[test]
    fn transfer_rejects_wrong_profiles_or_geometry_and_preserves_distinct_recipient_weights() {
        let (exact, paper) = pair(43);
        assert!(FrozenTransfer::new(&paper, &exact).is_err());
        assert!(FrozenTransfer::new(&exact, &exact).is_err());
        let device = exact.device();
        let mut changed = paper.run_config().clone();
        changed.model.max_positions -= 1;
        let mismatched = Decoder::init(&changed, &device, 42, 99).unwrap();
        assert!(FrozenTransfer::new(&exact, &mismatched).is_err());

        let transfer = FrozenTransfer::new(&exact, &paper).unwrap();
        let inputs = Tensor::from_data([[1, 7, 8, 9]], &device);
        let mask = Tensor::from_data([[true; 4]], &device);
        for schedule in TransferSchedule::ALL {
            let exact_scores = transfer
                .logits(TransferTrunk::Exact, schedule, inputs.clone(), &mask, 0)
                .unwrap();
            let paper_scores = transfer
                .logits(TransferTrunk::Paper, schedule, inputs.clone(), &mask, 0)
                .unwrap();
            assert_ne!(bits(exact_scores), bits(paper_scores));
        }
    }
}
