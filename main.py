import model
import utils
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
from config import DEVICE, EPOCHS, STYLE_PATH, CONTENT_PATH, OUTPUT_PATH, STYLE_WEIGHT, CONTENT_WEIGHT

# Load images
style_image = utils.load_image(STYLE_PATH)
content_image = utils.load_image(CONTENT_PATH)

# Load VGG
cnn = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(DEVICE).eval()
cnn_normalization_mean = torch.tensor([0.485, 0.456, 0.406]).to(DEVICE)
cnn_normalization_std = torch.tensor([0.229, 0.224, 0.225]).to(DEVICE)

# Initial target image
target_image = content_image.clone()

# Build model
model, style_losses, content_losses = model.style_cnn(
    cnn, DEVICE,
    cnn_normalization_mean, cnn_normalization_std,
    style_image, content_image
)

# Optimizer
optimizer = optim.LBFGS([target_image.requires_grad_()])

# Save best results
best_loss = [float("inf")]
best_img = [None]
run = [0]

# Style transfer
while run[0] < EPOCHS:

    def closure():

        target_image.data.clamp_(0, 1)
        optimizer.zero_grad()

        model(target_image)

        # Compute losses
        style_score = 0
        content_score = 0

        for s1 in style_losses:
            style_score += s1.loss
        for c1 in content_losses:
            content_score += c1.loss

        style_score *= STYLE_WEIGHT
        content_score *= CONTENT_WEIGHT

        loss = style_score + content_score
        loss.backward()

        # Save best image
        if loss.item() < best_loss[0]:
            best_loss[0] = loss.item()
            best_img[0] = target_image.clone().detach()

        run[0] += 1
        if run[0] % 10 == 0:
            print(f"Run: {run[0]}")
            print(f"Style Loss: {style_score.item():.4f}  Content Loss: {content_score.item():.4f}")
            print(f"Best Loss so far: {best_loss[0]:.4f}\n")

        return loss

    optimizer.step(closure)

# Final clamp + save best image
best_img[0].data.clamp_(0, 1)
utils.save_image(best_img[0], OUTPUT_PATH)

print("Saved best image at:", OUTPUT_PATH)
