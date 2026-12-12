# CSA3007 – Deep Learning Lab 
Artificial Neural Network (ANN) experiments implemented using TensorFlow/Keras and scikit-learn.

## Experiments

| # | Experiment | Dataset | Key Concepts | File |
|---|---|---|---|---|
| 1 | Handwritten Digit Recognition | MNIST | Feed-forward ANN, ReLU, Softmax, Backpropagation | `experiments/exp1_mnist_digit_recognition.ipynb` |
| 2 | Email/SMS Spam Classification | SMS Spam Collection | Text preprocessing, TF-IDF, Binary ANN, Sigmoid | `experiments/exp2_sms_spam_classification.ipynb` |
| 3 | House Price Prediction | California Housing | ANN Regression, Linear activation, MSE, Adam | `experiments/exp3_california_housing_regression.ipynb` |
| 4 | Multiclass Flower Classification | Iris | One-hot encoding, Softmax, Categorical Cross-Entropy | `experiments/exp4_iris_multiclass_classification.ipynb` |
| 5 | Hidden Layers & Hyperparameters | Breast Cancer Wisconsin | Depth, neurons, learning rate, batch size, dropout | `experiments/exp5_breast_cancer_hyperparameters.ipynb` |

## Setup & Execution

```bash
git clone [https://github.com/](https://github.com/)<your-username>/CSA3007-Deep-Learning-Lab.git
cd CSA3007-Deep-Learning-Lab
pip install -r requirements.txt