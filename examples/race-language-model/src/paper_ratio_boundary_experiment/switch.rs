//! Standalone selector over a fixed learned P3/L3 projected-input fixture.

mod fixtures;

use std::error::Error;

use burn::tensor::{Device, Tensor, TensorData};
use clap::{Parser, ValueEnum};
use race_language_model::{
    paper_ratio_boundary_experiment::{Projected, training_context, training_workspace},
    race::learned_paper_ratio_forward,
};
use serde_json::json;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
enum Kernel {
    /// Burn's supplied composed learned PaperRatio implementation.
    #[default]
    Supplied,
    /// The separate boundary-tape projected readout.
    Experiment,
}

#[derive(Parser)]
#[command(
    about = "Check a fixed learned PaperRatio fixture through one explicitly selected readout"
)]
struct Args {
    #[arg(long, value_enum, default_value_t)]
    kernel: Kernel,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let device = Device::flex().autodiff();
    let dims = [2, 2, 17, 4];
    let [q, k, v] = fixtures::projected_qkv(dims, &device).map(Tensor::require_grad);
    let validity = fixtures::mask_for(dims[2], &device);
    let planes = fixtures::fixed_planes(&device, dims[3]);
    let theta = Tensor::from_data([0.73_f32], &device).require_grad();
    let context = match args.kernel {
        Kernel::Supplied => {
            learned_paper_ratio_forward(
                q.clone(),
                k.clone(),
                v.clone(),
                &planes,
                &theta,
                Some(&validity),
                usize::MAX,
            )?
            .context
        }
        Kernel::Experiment => {
            let query = fixtures::learned_assignment(q.clone(), &planes, &theta, &validity);
            let key = fixtures::learned_assignment(k.clone(), &planes, &theta, &validity);
            training_context(
                Projected {
                    query: &query,
                    key: &key,
                    value: &v,
                    validity: Some(&validity),
                },
                training_workspace(dims)?.total_bytes,
            )?
        }
    };
    let upstream = Tensor::from_data(
        TensorData::new(fixtures::sample(dims.iter().product(), 3), dims),
        &device,
    );
    let gradients = (context.clone() * upstream).sum().backward();
    let context = fixtures::values(context);
    let [dq, dk, dv] = [q, k, v]
        .map(|tensor| fixtures::values(tensor.grad(&gradients).expect("tracked fixture input")));
    let dtheta = fixtures::values(theta.grad(&gradients).expect("tracked fixture beta"));
    if context
        .iter()
        .chain(&dq)
        .chain(&dk)
        .chain(&dv)
        .chain(&dtheta)
        .any(|x| !x.is_finite())
    {
        return Err("nonfinite context or gradient in the deterministic diagnostic".into());
    }
    println!(
        "{}",
        json!({
            "schema_version": 1,
            "kernel": args.kernel.to_possible_value().expect("known kernel").get_name(),
            "fixture": "learned-p3-l3-t17",
            "shape": dims,
            "context": context,
            "dq": dq,
            "dk": dk,
            "dv": dv,
            "dtheta": dtheta,
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_defaults_to_supplied_and_rejects_other_values() {
        assert_eq!(
            Args::try_parse_from(["fixture"]).unwrap().kernel,
            Kernel::Supplied
        );
        assert_eq!(
            Args::try_parse_from(["fixture", "--kernel", "experiment"])
                .unwrap()
                .kernel,
            Kernel::Experiment
        );
        assert_eq!(
            Args::try_parse_from(["fixture", "--kernel", "supplied"])
                .unwrap()
                .kernel,
            Kernel::Supplied
        );
        assert!(Args::try_parse_from(["fixture", "--kernel", "unknown"]).is_err());
    }
}
