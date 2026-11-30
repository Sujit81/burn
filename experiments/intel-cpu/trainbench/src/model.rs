//! A small pre-norm decoder-only transformer built from Burn's standard layers.

use crate::{config::FrozenConfig, data::HostBatch};
use burn::{
    nn::{
        Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig,
        attention::generate_autoregressive_mask,
        loss::CrossEntropyLossConfig,
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
    },
    prelude::*,
};

#[derive(Module, Debug)]
pub struct Gpt {
    token: Embedding,
    position: Embedding,
    encoder: TransformerEncoder,
    norm: LayerNorm,
    head: Linear,
}

impl Gpt {
    pub fn new(config: &FrozenConfig, device: &Device) -> Self {
        let m = &config.model;
        let vocab = config.tokenizer.vocab_size;
        Self {
            token: EmbeddingConfig::new(vocab, m.d_model).init(device),
            position: EmbeddingConfig::new(m.seq_len, m.d_model).init(device),
            encoder: TransformerEncoderConfig::new(m.d_model, m.d_ff, m.n_heads, m.n_layers)
                .with_dropout(m.dropout)
                .with_norm_first(true)
                .init(device),
            norm: LayerNormConfig::new(m.d_model).init(device),
            head: LinearConfig::new(m.d_model, vocab).init(device),
        }
    }

    /// Returns logits of shape `[batch, seq, vocab]` for token ids of shape `[batch, seq]`.
    pub fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [batch, seq] = tokens.dims();
        let device = tokens.device();
        let positions = Tensor::<1, Int>::arange(0..seq as i64, &device).reshape([1, seq]);
        let embedding = self.token.forward(tokens) + self.position.forward(positions);
        let mask = generate_autoregressive_mask(batch, seq, &device);
        let hidden = self
            .encoder
            .forward(TransformerEncoderInput::new(embedding).mask_attn(mask));
        self.head.forward(self.norm.forward(hidden))
    }

    /// Mean next-token cross-entropy over all positions of the batch.
    pub fn loss(&self, batch: &HostBatch, shape: [usize; 2], device: &Device) -> Tensor<1> {
        let [rows, seq] = shape;
        let inputs =
            Tensor::<2, Int>::from_data(TensorData::new(batch.inputs.clone(), shape), device);
        let targets = Tensor::<1, Int>::from_data(
            TensorData::new(batch.targets.clone(), [rows * seq]),
            device,
        );
        let logits = self.forward(inputs);
        let vocab = logits.dims()[2];
        let loss = CrossEntropyLossConfig::new().init(device);
        loss.forward(logits.reshape([rows * seq, vocab]), targets)
    }
}
