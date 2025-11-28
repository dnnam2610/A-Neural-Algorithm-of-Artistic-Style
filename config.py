import torch

DEVICE = torch.device('mps')
SIZE = 512
EPOCHS = 500
STYLE_PATH = 'style.jpg'
# STYLE_WEIGHT = 1000000
STYLE_WEIGHT = 20
CONTENT_PATH = 'content.jpeg'
CONTENT_WEIGHT = 1
OUTPUT_PATH = 'out_500.png'