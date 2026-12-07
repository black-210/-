const EPOCHS: usize = 5_000;
const LEARNING_RATE: f64 = 0.5;

fn sigmoid(
    values: &mathru::algebra::linear::matrix::General<f64>,
) -> mathru::algebra::linear::matrix::General<f64> {
    values.apply(&|value: &f64| 1.0 / (1.0 + (-*value).exp()))
}

fn sigmoid_derivative(
    activated_values: &mathru::algebra::linear::matrix::General<f64>,
) -> mathru::algebra::linear::matrix::General<f64> {
    activated_values.apply(&|value: &f64| *value * (1.0 - *value))
}

fn add_bias(
    values: &mathru::algebra::linear::matrix::General<f64>,
) -> mathru::algebra::linear::matrix::General<f64> {
    let (rows, columns) = values.dim();
    let mut column_major_values = std::vec::Vec::with_capacity(rows * (columns + 1));

    for column in 0..columns {
        for row in 0..rows {
            column_major_values.push(values[[row, column]]);
        }
    }

    column_major_values.extend(std::iter::repeat_n(1.0, rows));

    mathru::algebra::linear::matrix::General::new(rows, columns + 1, column_major_values)
}

fn elementwise_multiply(
    left: &mathru::algebra::linear::matrix::General<f64>,
    right: &mathru::algebra::linear::matrix::General<f64>,
) -> mathru::algebra::linear::matrix::General<f64> {
    let (rows, columns) = left.dim();
    assert_eq!(left.dim(), right.dim());

    let mut column_major_values = std::vec::Vec::with_capacity(rows * columns);
    for column in 0..columns {
        for row in 0..rows {
            column_major_values.push(left[[row, column]] * right[[row, column]]);
        }
    }

    mathru::algebra::linear::matrix::General::new(rows, columns, column_major_values)
}

fn forward(
    inputs_with_bias: &mathru::algebra::linear::matrix::General<f64>,
    hidden_weights: &mathru::algebra::linear::matrix::General<f64>,
    output_weights: &mathru::algebra::linear::matrix::General<f64>,
) -> (
    mathru::algebra::linear::matrix::General<f64>,
    mathru::algebra::linear::matrix::General<f64>,
    mathru::algebra::linear::matrix::General<f64>,
) {
    let hidden_values = inputs_with_bias * hidden_weights;
    let hidden_activations = sigmoid(&hidden_values);
    let hidden_activations_with_bias = add_bias(&hidden_activations);
    let output_values = &hidden_activations_with_bias * output_weights;
    let predictions = sigmoid(&output_values);

    (
        hidden_activations,
        hidden_activations_with_bias,
        predictions,
    )
    
}

fn train(
    inputs: &mathru::algebra::linear::matrix::General<f64>,
    targets: &mathru::algebra::linear::matrix::General<f64>,
) -> (
    mathru::algebra::linear::matrix::General<f64>,
    mathru::algebra::linear::matrix::General<f64>,
) {
    let inputs_with_bias = add_bias(inputs);
    let mut hidden_weights = mathru::algebra::linear::matrix::General::new(
        3,
        2,
        std::vec![4.0, 4.0, -2.0, 4.0, 4.0, -6.0],
    );
    let mut output_weights =
        mathru::algebra::linear::matrix::General::new(3, 1, std::vec![6.0, -12.0, -3.0]);
    let batch_scale = 1.0 / inputs.nrows() as f64;

    for _ in 0..EPOCHS {
        let (hidden_activations, hidden_activations_with_bias, predictions) =
            forward(&inputs_with_bias, &hidden_weights, &output_weights);

        let output_error = &predictions - targets;
        let output_delta =
            elementwise_multiply(&output_error, &sigmoid_derivative(&predictions)) * batch_scale;

        let output_gradient = mathru::algebra::linear::matrix::Transpose::transpose(
            hidden_activations_with_bias.clone(),
        ) * output_delta.clone();

        let hidden_output_weights = mathru::algebra::linear::matrix::General::new(
            2,
            1,
            std::vec![output_weights[[0, 0]], output_weights[[1, 0]]],
        );
        let hidden_error = &output_delta
            * &mathru::algebra::linear::matrix::Transpose::transpose(hidden_output_weights);
        let hidden_delta =
            elementwise_multiply(&hidden_error, &sigmoid_derivative(&hidden_activations));
        let hidden_gradient =
            mathru::algebra::linear::matrix::Transpose::transpose(inputs_with_bias.clone())
                * hidden_delta;

        hidden_weights = &hidden_weights - &(&hidden_gradient * &LEARNING_RATE);
        output_weights = &output_weights - &(&output_gradient * &LEARNING_RATE);
    }

    (hidden_weights, output_weights)
}

fn main() {
    let inputs = mathru::algebra::linear::matrix::General::new(
        4,
        2,
        std::vec![0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    );
    let targets =
        mathru::algebra::linear::matrix::General::new(4, 1, std::vec![0.0, 1.0, 1.0, 0.0]);
    let inputs_with_bias = add_bias(&inputs);
    let (hidden_weights, output_weights) = train(&inputs, &targets);
    let (_, _, predictions) = forward(&inputs_with_bias, &hidden_weights, &output_weights);

    println!("XOR neural network trained using Mathru matrix operations:");
    mathru::algebra::linear::matrix::General::column_iter_mut_immut(&inputs_with_bias, inputs.ncols(), inputs_with_bias.nrows());
    
    for row in 0..inputs.nrows() {
        let prediction = if predictions[[row, 0]] >= 0.5 {
            1.0
        } else {
            0.0
        };
        println!(
            "{:.0} XOR {:.0} = {:.0} (score {:.4})",
            inputs[[row, 0]],
            inputs[[row, 1]],
            prediction,
            predictions[[row, 0]]
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn trains_a_network_to_learn_xor() {
        let inputs = mathru::algebra::linear::matrix::General::new(
            4,
            2,
            std::vec![0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        );
        let targets =
            mathru::algebra::linear::matrix::General::new(4, 1, std::vec![0.0, 1.0, 1.0, 0.0]);
        let inputs_with_bias = super::add_bias(&inputs);
        let (hidden_weights, output_weights) = super::train(&inputs, &targets);
        let (_, _, predictions) =
            super::forward(&inputs_with_bias, &hidden_weights, &output_weights);

        for (row, expected) in [0.0, 1.0, 1.0, 0.0].into_iter().enumerate() {
            let predicted = if predictions[[row, 0]] >= 0.5 {
                1.0
            } else {
                0.0
            };
            assert_eq!(predicted, expected);
        }
    }
}
