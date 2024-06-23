# Studies in Neural Network Architectures

This repository is a curated collection of my personal experiments and implementations of various neural network architectures. As a senior machine learning engineer, I believe in staying current through hands-on practice. This project serves as my digital lab, where I deconstruct, build, and test everything from foundational concepts to state-of-the-art models.

The experiments range from building flexible Convolutional Neural Networks (CNNs) and solving classic physics problems with Deep Reinforcement Learning (DRL), to implementing the Transformer architecture from scratch and exploring advanced topics like Vision Transformers (ViT) and Denoising Diffusion Models (DDPMs).

## Project Structure

The repository is organized by the primary neural network paradigm being explored. Each folder contains one or more distinct experiments with its own `README.md` detailing the objectives, methods, and results.

```
.
├── advanced-concepts
│   ├── benchmarks-nn-frameworks/   # JAX vs. PyTorch vs. Keras (Benchmarking MNIST dataset)
│   ├── attention/                  # Transformer from scratch for Eng-De translation
│   ├── diffusion/                  # Denoising Diffusion Probabilistic Models (DDPM) on MNIST
│   ├── machine-translation/        # Nepali-to-English translation with PyTorch Transformers
│   └── vision-transformers/        # Fine-tuning ViT for image classification on CIFAR-100
│
│
├── deep-reinforcement-learning
│   └── brachistochrone/        # Solving the Brachistochrone problem with DDPG
│
├── recurrent-neural-nets
│   └── lstm/                   # Using LSTMs to predict behavior in chaotic systems
|
├── convolutional-neural-nets
│   ├── cnn-advanced-architecture/    # Flexible, JSON-configurable CNN for FER2013, MNIST, CIFAR
│   ├── cnn-advanced-architecture-3D/ # 3D-CNN for LUNA16 medical imaging dataset
│   ├── cnn-learning-hyper-params/    # Automating hyperparameter tuning for CNNs
│   ├── ann-tensorflow/     # Building convolutional neural networks from scratch using tensorflow
│   └── neural_style_transfer/        # Neural Style Transfer with VGG-19 and Keras
|
├── deep-neural-nets
│   └── ann-numpy/          # Building artificial neural networks from scratch using numpy
│   ├── ann-tensorflow/     # Building artificial neural networks from scratch using tensorflow
│   └── complex-ann         # Building complex valued neural networks from scratch using numpy
│
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Experiments Overview

### Advanced Concepts
-   **Attention**: A from-the-ground-up implementation of the original "Attention Is All You Need" Transformer model for an English-to-German translation task.
-   **Machine Translation**: A practical application of PyTorch's built-in Transformer modules to create a Nepali-to-English translation model.
-   **Vision Transformers (ViT)**: An exploration into applying Transformers to computer vision by fine-tuning a pre-trained ViT on the CIFAR-100 dataset.
-   **Diffusion Models**: A first-principles implementation of a Denoising Diffusion Probabilistic Model (DDPM) to generate images, trained on the MNIST dataset.

### Convolutional Neural Networks (CNNs)
-   **CNN Advanced Architecture**: A project focused on creating a flexible CNN class whose architecture can be defined dynamically from a JSON object, tested on FER2013, MNIST, and CIFAR datasets.
-   **3D-CNN Advanced Architecture**: An extension of the advanced CNN architecture to 3D, designed to handle volumetric data like CT scans from the LUNA16 lung nodule dataset.
-   **CNN Hyper-parameter Learning**: An experiment in automating the discovery of optimal hyperparameters for a CNN using `RandomizedSearchCV`.
-   **Neural Style Transfer**: An implementation of the classic NST algorithm using a pre-trained VGG-19 to blend content and style images, inspired by the art of Van Gogh.

### Deep Reinforcement Learning (DRL)
-   **Brachistochrone Problem**: A unique application of DRL to a classic physics problem. An agent using the DDPG algorithm learns the optimal path (a cycloid) for the fastest descent under gravity.

### Recurrent Neural Networks (RNNs)
-   **LSTM for Chaotic Systems**: An investigation into the limitations of traditional forecasting methods and the potential for LSTMs to predict the behavior of simple chaotic systems.

## Getting Started

To run these experiments, you can set up the environment using Docker or a local Python environment.

### Using Docker

The included `docker-compose.yml` file simplifies the setup, especially for leveraging GPU resources.

1.  **Install Docker and NVIDIA Container Toolkit**: Ensure you have Docker and the necessary drivers for GPU access within containers.
2.  **Build and Run the Container**:
    ```bash
    docker-compose up --build -d
    ```
3.  **Access the Container**:
    ```bash
    docker-compose exec dev bash
    ```

### Local Setup

1.  **Create a virtual environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate
    ```
2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Download SpaCy models** (for NLP tasks):
    ```bash
    python -m spacy download en_core_web_sm
    python -m spacy download de_core_news_sm
    ```
