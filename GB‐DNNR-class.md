# Overview
GB-DNNR is a base class for Gradient Boosted Deep Neural Network Regression, designed to provide a flexible and extensible framework for building additive deep regressors. It is authored by Seyedsaman Emami and Gonzalo Martínez-Muñoz and distributed under the GNU Lesser General Public License v2.1 (LGPL-2.1).

## Features
- Flexibility: The base class allows for easy extension and customization of gradient-boosted deep neural network regression models.

- Layer Freezing: Supports the freezing of intermediate layers, allowing the empowerment of the network with pre-trained frozen layers.

- Record Keeping: Optionally records training and validation losses for each boosting iteration, aiding in model evaluation and analysis.

- Early Stopping: Implements early stopping to prevent overfitting during the training process.

Here's a description of each hyperparameter:

- iter:

**Description**: Number of boosting iterations or base learners.

** Purpose**: Controls the number of base models to be sequentially added to the ensemble.

- eta:

**Description**: Shrinkage parameter.

**Purpose**: Scales the contribution of each base model, controlling the step size during the optimization process.

- learning_rate:

**Description**: Learning rate for the optimization algorithm used during training.

**Purpose**: Regulates the step size in the gradient descent optimization process.

- total_nn:

**Description**: Total number of neural networks divided by num_nn_step  to be trained during boosting.

**Purpose**: Specifies the overall number of neural networks that will be added to the ensemble.



- batch_size:

**Description**: Batch size used during the training of each deep neural network.

**Purpose**: Determines the number of samples used in each iteration of gradient descent during neural network training.

- early_stopping:

**Description**: Number of iterations without improvement to trigger early stopping.

**Purpose**: Helps prevent overfitting by stopping the training process when the model performance on validation data ceases to improve.

- random_state (default: None):

**Description**: Seed for random number generation.

**Purpose**: Ensures reproducibility by initializing the random number generator to a fixed state.

- l2:

**Description**: L2 regularization strength.

**Purpose**: Controls the amount of L2 regularization applied to the weights of the neural network layers.

- dropout:

**Description**: Dropout rate, specifying the fraction of input units to drop during training.

**Purpose**: Helps prevent overfitting by randomly dropping a fraction of input units.

- record:

**Description**: Flag to enable or disable recording of training and validation losses.

**Purpose**: If enabled, the model will record losses for analysis and evaluation.

- freezing (default: True):
**Description**: Flag to enable or disable layer freezing of intermediate layers.

**Purpose**: If enabled, freezes certain layers in each neural network, potentially leveraging pre-trained layers for improved performance.