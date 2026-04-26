import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
from google.colab import drive
import matplotlib.pyplot as plt
import numpy as np
import cv2
from PIL import Image
import time

print("FORCING GPU USAGE")
if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    print(f"GPU ACTIVATED: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("GPU not available - using CPU")
print(f"Device: {device}")

drive.mount('/content/drive')
BASE = "/content/drive/MyDrive/note_project"
train_dir = BASE + "/train"
test_dir = BASE + "/test"

print("Loading data")
transform = transforms.Compose([transforms.Resize((128, 128)),transforms.ToTensor(),])
train_ds=datasets.ImageFolder(train_dir, transform=transform)
test_ds=datasets.ImageFolder(test_dir, transform=transform)
print(f"Train:{len(train_ds)},Test:{len(test_ds)}")
print(f"Classes:{train_ds.classes}")
train_loader=DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
test_loader=DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)