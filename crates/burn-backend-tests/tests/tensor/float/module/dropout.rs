use super::*;
use burn_tensor::{ElementConversion, module};

const PROB: f64 = 0.25;
/// Two blocks of a backend that draws in blocks of 65,536 elements, as Flex does.
const SIZE: usize = 1 << 17;

fn kept_value() -> FloatElem {
    (1.0 / (1.0 - PROB)).elem()
}

#[test]
fn dropout_zeroes_or_scales_each_element_and_keeps_the_keep_probability() {
    let input = TestTensor::<1>::ones([SIZE], &Default::default());

    let output = module::dropout(input, PROB);

    let values = output.into_data().try_to_vec::<FloatElem>().unwrap();
    let (zero, kept) = (0.elem::<FloatElem>(), kept_value());
    assert!(
        values.iter().all(|value| *value == zero || *value == kept),
        "every element is 0 or 1 / (1 - prob)"
    );
    let kept_rate = values.iter().filter(|value| **value == kept).count() as f64 / SIZE as f64;
    // 8 standard deviations of the 131,072 draws.
    assert!(
        (kept_rate - (1.0 - PROB)).abs() < 0.01,
        "kept {kept_rate} of the elements"
    );
}

#[test]
fn dropout_multiplies_the_input_by_its_mask() {
    // Distinct inputs, so a mask applied to the wrong element would show.
    let data: Vec<f32> = (0..SIZE).map(|i| (i % 7 + 1) as f32).collect();
    let input = TestTensor::<1>::from_data(data.as_slice(), &Default::default());

    let output = module::dropout(input, PROB);

    let values = output.into_data().try_to_vec::<FloatElem>().unwrap();
    let kept = kept_value().elem::<f32>();
    for (i, (value, x)) in values.iter().zip(&data).enumerate() {
        let value = value.elem::<f32>();
        let scaled = x * kept;
        assert!(
            value == 0.0 || (value - scaled).abs() <= 1e-2 * scaled,
            "element {i}: dropout({x}) = {value}, expected 0 or {scaled}"
        );
    }
}

#[test]
#[should_panic(expected = "Dropout probability")]
fn dropout_rejects_a_probability_of_one() {
    let input = TestTensor::<1>::ones([4], &Default::default());

    let _ = module::dropout(input, 1.0);
}
