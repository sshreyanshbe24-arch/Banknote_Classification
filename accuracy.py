import matplotlib.pyplot as plt

plt.figure(figsize=(14, 5))

# Accuracy graph
plt.subplot(1, 2, 2)

plt.plot(range(1, len(train_accuracies)+1), train_accuracies, marker='o', linewidth=2, label='Train Accuracy')
plt.plot(range(1, len(val_accuracies)+1), val_accuracies,marker='s', linewidth=2, label='Validation Accuracy')

plt.title('Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy %')
plt.ylim(0, 100)
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
