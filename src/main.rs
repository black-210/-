use std::ops::IndexMut;

use mathru::{algebra::linear::matrix::General, matrix};

fn xor_network(inputs: &General<f64>) -> General<f64> {
    let weligt = mathru::algebra::abstr::MagmaAdd::abstract_add(&inputs, &matrix![
        0.5, 0.5;
        0.5, 0.5
    ]);
    let a = mathru::algebra::linear::matrix::General::try_from([
        [weligt[[0, 0]].tanh(), weligt[[0, 1]].tanh()],
        [weligt[[1, 0]].tanh(), weligt[[1, 1]].tanh()],
        [weligt[[2, 0]].tanh(), weligt[[2, 1]].tanh()],
        [weligt[[3, 0]].tanh(), weligt[[3, 1]].tanh()]
    ]).unwrap();
    let b = mathru::analysis::differential_equation::ordinary::ExplicitInitialValueProblem::new(
        &a,
        match &a {
            General::Matrix(m) => m,
        },
    );
    let c = mathru::algebra::linear::matrix::General::givens(0, 1, 2, 0.10, 0.55);
    c.into_iter();
    assert_eq!(c.nrows(), 4);
    let d = matrix![
        1.0, 0.0;
        0.03, 0.05;
        0.80, 0.90;
        1.0, 1.5;
        2.6, 2.85
    ];
    let e  = mathru::algebra::linear::matrix::HessenbergDec::
}

fn main() {
    let inputs = matrix![
        0.0, 0.0;
        0.0, 1.0;
        1.0, 0.0;
        1.0, 1.0
    ];
    let predictions = xor_network(&inputs);

    println!("XOR Network Predictions:");
    for row in 0..predictions.nrows() {
        println!(
            "Input: ({}, {}) => Output: {}",
            inputs[[row, 0]],
            inputs[[row, 1]],
            predictions[[row, 0]]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xor_network() {
        let inputs = matrix![
            0.0, 0.0;
            0.0, 1.0;
            1.0, 0.0;
            1.0, 1.0
        ];
        let expected_outputs = matrix![
            0.0;
            1.0;
            1.0;
            0.0
        ];

        let predictions = xor_network(&inputs);

        for row in 0..predictions.nrows() {
            assert_eq!(predictions[[row, 0]], expected_outputs[[row, 0]]);
        }
    }
  
}
