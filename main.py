from google.colab import drive
drive.mount('/content/drive')
import torch
import torch.nn as nn
from torchvision import models



import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms, datasets



ckpt_path = "/content/drive/MyDrive/note_project/banknote_model_complete2.pth"
checkpoint = torch.load(ckpt_path, map_location='cpu')

model = models.resnet18(pretrained=False)
num_features = model.fc.in_features
model.fc = nn.Sequential(
           nn.Dropout(0.2),
           nn.Linear(num_features, 128),
           nn.ReLU(),
           nn.Dropout(0.2),
           nn.Linear(128, 1),
           nn.Sigmoid())

new_state_dict = { k.replace("module.",""): v
                   for k,v in checkpoint["model_state_dict"].items() }

model.load_state_dict(new_state_dict)
model.eval()

train_accuracies = checkpoint.get('train_accuracies', [])
train_losses = checkpoint.get('train_losses', [])
val_accuracies = checkpoint.get('val_accuracies', [])
val_losses = checkpoint.get('val_losses', [])
test_acc = checkpoint.get('final_test_accuracy', None)

print("Model and logs restored successfully!")




transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)



def test_single_image(image_path):
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        prediction = output.item()
        class_name = "REAL" if prediction > 0.5 else "FAKE"

    test_acc_display = f"{test_acc:.1f}%" if isinstance(test_acc, (int, float)) else "Not Saved"

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title('Input Banknote Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    color = 'green' if class_name == "REAL" else 'red'

    plt.text(0.5, 0.6, class_name, fontsize=24, ha='center', va='center', color=color, fontweight='bold')
    plt.text(0.5, 0.2, 'Banknote Classifier', fontsize=12, ha='center', va='center', alpha=0.8)

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.axis('off')

    plt.title('Classification Result', fontsize=14)
    plt.tight_layout()
    plt.show()

    #print(f"Prediction: {class_name}")
    #print(f"Model Accuracy: {test_acc_display}")

    return class_name
#test_single_image("/content/drive/MyDrive/note_project/test/fake/1.jpeg")
test_single_image("/content/drive/MyDrive/note_project/test/real/1.jpg")
#test_single_image("fifty.jpg")