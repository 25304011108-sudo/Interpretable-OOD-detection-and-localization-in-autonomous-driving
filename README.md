# Reproducing the Experiments

This repository contains the implementation of a Variational Autoencoder (VAE)-based approach for Out-of-Distribution (OOD) detection and localization in autonomous driving scenes.

Please follow the steps below to set up the environment and run the experiments.

## Step 1) Download the Repository

Clone the repository using the following commands:

```bash
git clone <YOUR-REPOSITORY-URL>
cd <YOUR-REPOSITORY-NAME>
```

## Step 2) Installation

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

For GPU support, install a compatible version of PyTorch by following the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Step 3) Train the VAE Model

1. Open `training.py`.
2. Configure the dataset path and training parameters.
3. Specify the model checkpoint output path.
4. Run the training script:

   ```bash
   python training.py
   ```

5. Verify that the trained model checkpoint is saved at the configured location.

## Step 4) Run OOD Detection and Localization

1. Open `testing.py`.
2. Configure the training reference-image directory, test-image directory, and model checkpoint path.
3. Specify the output directory and localization parameters.
4. Run the testing script:

   ```bash
   python testing.py
   ```

5. Inspect the generated highlighted images, localization masks, and CSV results in the configured output directory.
