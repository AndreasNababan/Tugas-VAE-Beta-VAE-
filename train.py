import os
import torch
import torchvision
import matplotlib.pyplot as plt

from tqdm import tqdm
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from models.beta_vae import BetaVAE


print(os.listdir("dataset/train"))

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

# Hyperparameter
IMAGE_SIZE = 64
BATCH_SIZE = 32
LATENT_DIM = 128
EPOCHS = 30
LEARNING_RATE = 0.0002
BETA = 4

# Output folder
os.makedirs("outputs/reconstructions", exist_ok=True)
os.makedirs("outputs/samples", exist_ok=True)

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])
# Dataset
train_dataset = ImageFolder(
    root="dataset/train",
    transform=transform
)

# DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("Jumlah data:", len(train_dataset))

# Model
model = BetaVAE(latent_dim=LATENT_DIM).to(device)

# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# History
total_losses = []
recon_losses = []
kl_losses = []

# Training
for epoch in range(EPOCHS):

    model.train()

    total_epoch = 0
    recon_epoch = 0
    kl_epoch = 0

    loop = tqdm(train_loader)

    for images, _ in loop:

        images = images.to(device)

        optimizer.zero_grad()

        reconstructions, mu, logvar = model(images)

        total_loss, recon_loss, kl_loss = model.loss_function(
            reconstructions,
            images,
            mu,
            logvar,
            beta=BETA
        )

        total_loss.backward()

        optimizer.step()

        total_epoch += total_loss.item()
        recon_epoch += recon_loss.item()
        kl_epoch += kl_loss.item()

        loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
        loop.set_postfix(
            total_loss=total_loss.item(),
            recon_loss=recon_loss.item(),
            kl_loss=kl_loss.item()
        )

    avg_total = total_epoch / len(train_loader)
    avg_recon = recon_epoch / len(train_loader)
    avg_kl = kl_epoch / len(train_loader)

    total_losses.append(avg_total)
    recon_losses.append(avg_recon)
    kl_losses.append(avg_kl)

    print(f"\nEpoch {epoch+1}")
    print(f"Total Loss : {avg_total:.4f}")
    print(f"Recon Loss : {avg_recon:.4f}")
    print(f"KL Loss    : {avg_kl:.4f}")

    # Save reconstruction
    if epoch % 5 == 0:

        comparison = torch.cat([
            images[:8],
            reconstructions[:8]
        ])

        torchvision.utils.save_image(
            comparison,
            f"outputs/reconstructions/epoch_{epoch+1}.png",
            normalize=True,
            nrow=8
        )

# Save model
torch.save(model.state_dict(), "beta_vae.pth")

# Generate sample images
with torch.no_grad():

    z = torch.randn(16, LATENT_DIM).to(device)

    samples = model.decode(z)

    torchvision.utils.save_image(
        samples,
        "outputs/samples/generated.png",    
        normalize=True,
        nrow=4
    )

# Plot loss graph
plt.figure(figsize=(10,5))

plt.plot(total_losses, label="Total Loss")
plt.plot(recon_losses, label="Reconstruction Loss")
plt.plot(kl_losses, label="KL Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")

plt.legend()

plt.savefig("outputs/loss_graph.png")

print("\nTraining selesai!")