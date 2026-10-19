
# -------------------- Import Libraries --------------------

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms

from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from tqdm import tqdm


# -------------------- Configuration --------------------

seed = 42

torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Device:", device)

torch.backends.cudnn.benchmark = True

# -------------------- Hyperparameters --------------------

latent_dims = 10
num_epochs = 100
batch_size = 32
capacity = 32
learning_rate = 1e-4
d = 256

base_dir = r"PATH_TO_YOUR_DATASET"

# -------------------- VAE Architecture --------------------

class VariationalAutoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        c = capacity

        # Encoder: Convolutional layers
        self.conv1 = nn.Conv2d(3, c, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(c)

        self.conv2 = nn.Conv2d(c, c * 2, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(c * 2)

        self.conv3 = nn.Conv2d(c * 2, c * 4, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(c * 4)

        self.conv4 = nn.Conv2d(c * 4, c * 8, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(c * 8)

        self.pool = nn.MaxPool2d(kernel_size=2, return_indices=True, ceil_mode=True)
        self.activation = nn.ELU()

        self.dense1 = nn.Linear(int(8 * c * d * d / 256), 257)
        self.fc_mu = nn.Linear(257, latent_dims)
        self.fc_logvar = nn.Linear(257, latent_dims)

        # Decoder: Fully connected layers
        self.decoder_input = nn.Linear(latent_dims, 257)
        self.decoder_dense = nn.Linear(257, int(8 * c * d * d / 256))

        # Decoder: Unpooling layers
        self.unpool = nn.MaxUnpool2d(kernel_size=2)

        # Decoder: Transposed convolutional layers
        self.deconv1 = nn.ConvTranspose2d(c * 8, c * 4, 3, 1, 1)
        self.bn5 = nn.BatchNorm2d(c * 4)

        self.deconv2 = nn.ConvTranspose2d(c * 4, c * 2, 3, 1, 1)
        self.bn6 = nn.BatchNorm2d(c * 2)

        self.deconv3 = nn.ConvTranspose2d(c * 2, c, 3, 1, 1)
        self.bn7 = nn.BatchNorm2d(c)

        self.deconv4 = nn.ConvTranspose2d(c, 3, 3, 1, 1)
        self.bn8 = nn.BatchNorm2d(3)

        self.output_activation = nn.Sigmoid()

    # -------------------- Reparameterization --------------------

    def latent_sample(self, mu, logvar):

        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.empty_like(std).normal_()
            return mu + eps * std

        return mu

    # -------------------- Forward Pass --------------------

    def forward(self, x):

        # Encoder
        x = self.activation(self.bn1(self.conv1(x)))
        x, indices1 = self.pool(x)

        x = self.activation(self.bn2(self.conv2(x)))
        x, indices2 = self.pool(x)

        x = self.activation(self.bn3(self.conv3(x)))
        x, indices3 = self.pool(x)

        x = self.activation(self.bn4(self.conv4(x)))
        x, indices4 = self.pool(x)

        x = x.reshape(x.size(0), -1)
        x = self.activation(self.dense1(x))

        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        z = self.latent_sample(mu, logvar)

        # Decoder: Fully connected layers
        x = self.activation(self.decoder_input(z))
        x = self.activation(self.decoder_dense(x))

        x = x.reshape(x.size(0), c_channels(), d // 16, d // 16)

        # Decoder: Unpooling and transposed convolutions
        x = self.unpool(x, indices4)
        x = self.activation(self.bn5(self.deconv1(x)))

        x = self.unpool(x, indices3)
        x = self.activation(self.bn6(self.deconv2(x)))

        x = self.unpool(x, indices2)
        x = self.activation(self.bn7(self.deconv3(x)))

        x = self.unpool(x, indices1)

        # Final layer matches the expanded decoder
        x = self.bn8(self.deconv4(x))
        reconstruction = self.output_activation(x)

        return reconstruction, mu, logvar


def c_channels():
    return capacity * 8


# -------------------- Loss Function --------------------

def vae_loss(recon_x, x, mu, logvar):

    recon_loss = F.binary_cross_entropy(recon_x.float().reshape(-1, 3 * d * d), x.float().reshape(-1, 3 * d * d), reduction="sum")
    kldivergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    total_loss = recon_loss + 100 * kldivergence
    return total_loss, recon_loss, kldivergence


# -------------------- Training --------------------

def main():

    img_transform = transforms.Compose([transforms.Resize((d, d)), transforms.ToTensor()])

    train_dataset = ImageFolder(os.path.join(base_dir, "Training"),transform=img_transform)

    validation_dataset = ImageFolder(os.path.join(base_dir, "Validation"),transform=img_transform)

    test_dataset = ImageFolder(os.path.join(base_dir, "Testing"),transform=img_transform)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False,num_workers=4, pin_memory=torch.cuda.is_available())
    vae = VariationalAutoencoder().to(device)
    vae = vae.to(memory_format=torch.channels_last)
    optimizer = optim.Adam(vae.parameters(), lr=learning_rate, weight_decay=1e-5)

    train_loss_avg = []
    recon_loss_avg = []
    KL_avg = []

    for epoch in range(num_epochs):

        vae.train()

        if epoch > 70:
            lr = 1e-6
        elif epoch > 30:
            lr = 1e-5
        else:
            lr = learning_rate

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        train_loss_epoch = 0.0
        recon_loss_epoch = 0.0
        KL_epoch = 0.0
        num_batches = 0

        progress_bar = tqdm(train_dataloader, desc=f"Epoch [{epoch + 1}/{num_epochs}]")

        for image_batch, _ in progress_bar:

            image_batch = image_batch.to(device, memory_format=torch.channels_last)

            optimizer.zero_grad()

            recon_batch, mu, logvar = vae(image_batch)

            loss, recon_loss, kldivergence = vae_loss(recon_batch, image_batch, mu, logvar)

            loss.backward()
            optimizer.step()

            train_loss_epoch += loss.item()
            recon_loss_epoch += recon_loss.item()
            KL_epoch += kldivergence.item()
            num_batches += 1

            progress_bar.set_postfix(loss=f"{loss.item():.2f}", recon=f"{recon_loss.item():.2f}", KL=f"{kldivergence.item():.2f}")

        train_loss_avg.append(train_loss_epoch / num_batches)
        recon_loss_avg.append(recon_loss_epoch / num_batches)
        KL_avg.append(KL_epoch / num_batches)

        print(f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Loss: {train_loss_avg[-1]:.4f} "
            f"Reconstruction: {recon_loss_avg[-1]:.4f} "
            f"KL: {KL_avg[-1]:.4f}")


    os.makedirs("models", exist_ok=True)

    torch.save(vae.state_dict(), os.path.join("models", "vae_model.pth"))

    np.savez(os.path.join("models", "training_history.npz"), train_loss=np.array(train_loss_avg), reconstruction_loss=np.array(recon_loss_avg), kl_loss=np.array(KL_avg))
if __name__ == "__main__":
    main()
