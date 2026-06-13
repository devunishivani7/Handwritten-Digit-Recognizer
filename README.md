# Handwritten Digit Recognizer using PyTorch

## Overview

This project implements a Handwritten Digit Recognition model using PyTorch and the MNIST dataset. The model is trained to classify handwritten digits from 0 to 9 using a fully connected neural network.

The project demonstrates the complete deep learning workflow, including:

* Loading and preprocessing data
* Creating DataLoaders
* Building a neural network
* Training the model
* Evaluating performance on test data

## Dataset

The model uses the MNIST dataset:

* 60,000 training images
* 10,000 testing images
* Grayscale images
* Image size: 28 × 28 pixels
* 10 classes (digits 0–9)

## Model Architecture

Input Layer:

* 784 neurons (28 × 28 flattened image)

Hidden Layer 1:

* 128 neurons
* ReLU Activation

Hidden Layer 2:

* 64 neurons
* ReLU Activation

Output Layer:

* 10 neurons (digits 0–9)

## Technologies Used

* Python
* PyTorch
* Torchvision

## Training Configuration

* Loss Function: CrossEntropyLoss
* Optimizer: Adam
* Learning Rate: 0.001
* Epochs: 5
* Batch Size: 64

## Results

Training Loss:

* Epoch 1: 0.3411
* Epoch 2: 0.1404
* Epoch 3: 0.0973
* Epoch 4: 0.0725
* Epoch 5: 0.0570

Test Accuracy:

* 97.32%

## Project Structure

```text
Handwritten-Digit-Recognizer/
│
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd Handwritten-Digit-Recognizer
```

Create and activate a virtual environment:

```bash
python -m venv dl_env
```

Windows:

```bash
dl_env\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python train.py
```

## Learning Outcomes

Through this project, the following deep learning concepts were implemented and understood:

* Neural Networks
* Forward Propagation
* Backpropagation
* Activation Functions (ReLU)
* Cross Entropy Loss
* Adam Optimizer
* DataLoader
* Multi-Class Classification
* Model Evaluation

## Future Improvements

* Implement Convolutional Neural Networks (CNNs)
* Add model checkpoint saving
* Visualize predictions on sample images
* Experiment with different architectures and hyperparameters

## Author

Developed as a Deep Learning practice project using PyTorch and the MNIST dataset.
