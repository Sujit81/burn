//! Checked next-token collation for the miniature language model.

use burn::tensor::{Bool, DType, Device, Int, Tensor, TensorData};
use std::{error::Error, fmt};

/// Determines whether a short window retains its last, unpaired input token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InputMode {
    /// Keep only positions with a next-token target.
    #[default]
    Paired,
    /// Keep a short window's last token as a valid input, with an invalid target.
    /// A full window already occupies every input position with pairs.
    IncludeTerminal,
}

/// Parameters for building fixed-width batches of unpadded token windows.
pub struct TokenBatcher {
    /// Number of inputs and targets per row after padding.
    pub width: usize,
    /// Number of IDs in the vocabulary.
    pub vocab_size: usize,
    /// In-range ID used exclusively for padding.
    pub pad_id: u32,
    /// Input validity policy.
    pub input_mode: InputMode,
}

/// Token tensors and independent validity masks, all shaped `[batch, width]`.
#[derive(Debug)]
pub struct TokenBatch {
    /// Input token IDs, right-padded with PAD.
    pub inputs: Tensor<2, Int>,
    /// Next-token target IDs, right-padded with PAD.
    pub targets: Tensor<2, Int>,
    /// True at valid input positions.
    pub input_validity: Tensor<2, Bool>,
    /// True at positions with a supervised target.
    pub target_validity: Tensor<2, Bool>,
    /// Total valid input positions.
    pub input_count: usize,
    /// Total supervised target positions.
    pub supervised_count: usize,
}

/// A batch rejected before constructing tensor data.
#[derive(Debug, PartialEq, Eq)]
pub enum BatchError {
    /// The width or rectangular buffer is not representable.
    InvalidShape,
    /// Vocabulary or PAD ID is incompatible with I32 token tensors.
    InvalidVocabulary,
    /// The selected device does not support I32 token tensors.
    UnsupportedDevice,
    /// A token window exceeds the configured width plus one.
    WindowTooLong {
        /// Zero-based index of the window in the batch.
        row: usize,
        /// Actual window length before shifting.
        length: usize,
        /// Maximum legal window length.
        max_tokens: usize,
    },
    /// An unpadded window contains PAD or an out-of-vocabulary ID.
    IllegalToken {
        /// Zero-based index of the window in the batch.
        row: usize,
        /// Offset of the token in the unpadded window.
        position: usize,
        /// Rejected ID.
        id: u32,
    },
    /// No row contains a next-token pair.
    NoSupervisedTargets,
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape => write!(f, "batch width, shape or buffer size is invalid"),
            Self::InvalidVocabulary => {
                write!(f, "vocabulary and PAD ID must fit I32 token tensors")
            }
            Self::UnsupportedDevice => write!(f, "batch device does not support I32 token tensors"),
            Self::WindowTooLong {
                row,
                length,
                max_tokens,
            } => write!(
                f,
                "batch row {row} contains {length} tokens, with a limit of {max_tokens}"
            ),
            Self::IllegalToken { row, position, id } => write!(
                f,
                "batch row {row} contains illegal token ID {id} at offset {position}"
            ),
            Self::NoSupervisedTargets => write!(f, "batch has no supervised next-token targets"),
        }
    }
}

impl Error for BatchError {}

impl TokenBatcher {
    /// Shift, pad and collate whole token windows. Each token is validated against the vocabulary.
    ///
    /// Individual windows may contribute zero targets. A batch must have at least one target.
    /// The input and target masks use the device's default Boolean storage.
    pub fn collate<T: AsRef<[u32]>>(
        &self,
        rows: &[T],
        device: &Device,
    ) -> Result<TokenBatch, BatchError> {
        let max_tokens = self
            .width
            .checked_add(1)
            .filter(|_| self.width > 0)
            .ok_or(BatchError::InvalidShape)?;
        let elements = rows
            .len()
            .checked_mul(self.width)
            .ok_or(BatchError::InvalidShape)?;
        // Device Boolean storage uses up to four bytes per element.
        let bytes_per_position = 2 * (size_of::<i32>() + size_of::<u32>());
        elements
            .checked_mul(bytes_per_position)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(BatchError::InvalidShape)?;
        let pad = i32::try_from(self.pad_id).map_err(|_| BatchError::InvalidVocabulary)?;
        if self.pad_id as usize >= self.vocab_size || self.vocab_size > i32::MAX as usize + 1 {
            return Err(BatchError::InvalidVocabulary);
        }

        let rows: Vec<_> = rows.iter().map(AsRef::as_ref).collect();
        let mut input_count = 0;
        let mut supervised_count = 0;
        for (row, &tokens) in rows.iter().enumerate() {
            if tokens.len() > max_tokens {
                return Err(BatchError::WindowTooLong {
                    row,
                    length: tokens.len(),
                    max_tokens,
                });
            }
            for (position, &id) in tokens.iter().enumerate() {
                if id as usize >= self.vocab_size || id == self.pad_id {
                    return Err(BatchError::IllegalToken { row, position, id });
                }
            }
            let (inputs, targets) = self.valid_lengths(tokens.len());
            input_count += inputs;
            supervised_count += targets;
        }
        if supervised_count == 0 {
            return Err(BatchError::NoSupervisedTargets);
        }
        if !device.supports_dtype(DType::I32) {
            return Err(BatchError::UnsupportedDevice);
        }

        let mut inputs = vec![pad; elements];
        let mut targets = vec![pad; elements];
        let mut input_validity = vec![false; elements];
        let mut target_validity = vec![false; elements];
        for (row, &tokens) in rows.iter().enumerate() {
            let offset = row * self.width;
            let (inputs_len, targets_len) = self.valid_lengths(tokens.len());
            // The vocabulary checks above bound every ID to the range of I32.
            for (index, &token) in tokens.iter().take(inputs_len).enumerate() {
                inputs[offset + index] = token as i32;
            }
            for (index, &token) in tokens.iter().skip(1).enumerate() {
                targets[offset + index] = token as i32;
            }
            input_validity[offset..offset + inputs_len].fill(true);
            target_validity[offset..offset + targets_len].fill(true);
        }
        let shape = [rows.len(), self.width];
        let integer = (device, DType::I32);
        Ok(TokenBatch {
            inputs: Tensor::from_data(TensorData::new(inputs, shape), integer),
            targets: Tensor::from_data(TensorData::new(targets, shape), integer),
            input_validity: Tensor::from_data(TensorData::new(input_validity, shape), device),
            target_validity: Tensor::from_data(TensorData::new(target_validity, shape), device),
            input_count,
            supervised_count,
        })
    }

    fn valid_lengths(&self, token_count: usize) -> (usize, usize) {
        let targets = token_count.saturating_sub(1);
        let inputs = match self.input_mode {
            InputMode::Paired => targets,
            InputMode::IncludeTerminal => token_count.min(self.width),
        };
        (inputs, targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BATCHER: TokenBatcher = TokenBatcher {
        width: 5,
        vocab_size: 8,
        pad_id: 0,
        input_mode: InputMode::Paired,
    };

    #[test]
    fn shifts_eos_and_right_pads_both_paired_rows() {
        let device = Device::flex();
        let batch = BATCHER
            .collate(&[&[1, 3, 4, 2][..], &[1, 2]], &device)
            .unwrap();
        assert_eq!(batch.inputs.dims(), [2, 5]);
        assert_eq!(batch.targets.dims(), [2, 5]);
        assert_eq!(batch.inputs.dtype(), DType::I32);
        assert_eq!(batch.targets.dtype(), DType::I32);
        assert_eq!(
            batch.input_validity.dtype(),
            device.settings().bool_dtype.into()
        );
        assert_eq!(
            batch.target_validity.dtype(),
            device.settings().bool_dtype.into()
        );
        assert_eq!(
            batch.inputs.to_data().try_to_vec::<i32>().unwrap(),
            [1, 3, 4, 0, 0, 1, 0, 0, 0, 0]
        );
        assert_eq!(
            batch.targets.to_data().try_to_vec::<i32>().unwrap(),
            [3, 4, 2, 0, 0, 2, 0, 0, 0, 0]
        );
        let valid = [
            true, true, true, false, false, true, false, false, false, false,
        ];
        assert_eq!(
            batch
                .input_validity
                .to_data_as::<bool>()
                .try_to_vec::<bool>()
                .unwrap(),
            valid
        );
        assert_eq!(
            batch
                .target_validity
                .to_data_as::<bool>()
                .try_to_vec::<bool>()
                .unwrap(),
            valid
        );
        assert_eq!((batch.input_count, batch.supervised_count), (4, 4));
    }

    #[test]
    fn terminal_inputs_and_zero_target_rows_keep_independent_masks() {
        let device = Device::flex();
        let batch = TokenBatcher {
            input_mode: InputMode::IncludeTerminal,
            pad_id: 7,
            ..BATCHER
        }
        .collate(&[&[1, 3, 4, 2][..], &[5], &[]], &device)
        .unwrap();
        assert_eq!(
            batch.inputs.to_data().try_to_vec::<i32>().unwrap(),
            [1, 3, 4, 2, 7, 5, 7, 7, 7, 7, 7, 7, 7, 7, 7]
        );
        assert_eq!(
            batch.targets.to_data().try_to_vec::<i32>().unwrap(),
            [3, 4, 2, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]
        );
        assert_eq!(
            batch
                .input_validity
                .to_data_as::<bool>()
                .try_to_vec::<bool>()
                .unwrap(),
            [
                true, true, true, true, false, true, false, false, false, false, false, false,
                false, false, false
            ]
        );
        assert_eq!(
            batch
                .target_validity
                .to_data_as::<bool>()
                .try_to_vec::<bool>()
                .unwrap(),
            [
                true, true, true, false, false, false, false, false, false, false, false, false,
                false, false, false
            ]
        );
        assert_eq!((batch.input_count, batch.supervised_count), (5, 3));
    }

    #[test]
    fn rejects_invalid_rows_vocabularies_and_supervision() {
        let device = Device::flex();
        for rows in [&[][..], &[&[][..], &[1]][..]] {
            for input_mode in [InputMode::Paired, InputMode::IncludeTerminal] {
                assert_eq!(
                    TokenBatcher {
                        input_mode,
                        ..BATCHER
                    }
                    .collate(rows, &device)
                    .unwrap_err(),
                    BatchError::NoSupervisedTargets
                );
            }
        }
        for id in [0, 8, u32::MAX] {
            assert_eq!(
                BATCHER.collate(&[[1, id]], &device).unwrap_err(),
                BatchError::IllegalToken {
                    row: 0,
                    position: 1,
                    id
                }
            );
        }
        assert_eq!(
            BATCHER.collate(&[[1; 7]], &device).unwrap_err(),
            BatchError::WindowTooLong {
                row: 0,
                length: 7,
                max_tokens: 6
            }
        );
        for width in [0, usize::MAX, isize::MAX as usize / 16 + 1] {
            assert_eq!(
                TokenBatcher { width, ..BATCHER }
                    .collate(&[[1, 2]], &device)
                    .unwrap_err(),
                BatchError::InvalidShape
            );
        }
        assert_eq!(
            TokenBatcher {
                pad_id: 8,
                ..BATCHER
            }
            .collate(&[[1, 2]], &device)
            .unwrap_err(),
            BatchError::InvalidVocabulary
        );
        assert_eq!(
            TokenBatcher {
                vocab_size: i32::MAX as usize + 2,
                ..BATCHER
            }
            .collate(&[[1, 2]], &device)
            .unwrap_err(),
            BatchError::InvalidVocabulary
        );
    }

    #[test]
    fn collates_the_same_slice_that_was_validated() {
        struct SwitchingRow(std::cell::Cell<bool>);

        impl AsRef<[u32]> for SwitchingRow {
            fn as_ref(&self) -> &[u32] {
                if self.0.replace(true) {
                    &[1, 99]
                } else {
                    &[1, 2]
                }
            }
        }

        let batch = BATCHER
            .collate(&[SwitchingRow(false.into())], &Device::flex())
            .unwrap();
        assert_eq!(
            batch.targets.to_data().try_to_vec::<i32>().unwrap(),
            [2, 0, 0, 0, 0]
        );
    }
}
