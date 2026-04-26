print("Loading pre-trained model for high accuracy...")
model = models.resnet18(pretrained=True)
for param in list(model.parameters())[:-20]:
    param.requires_grad = False
num_features=model.fc.in_features
model.fc=nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(num_features, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, 1),
    nn.Sigmoid())
model=model.to(device)
print(f"Model loaded on {next(model.parameters()).device}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

criterion=nn.BCELoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)
epochs=8
train_losses=[]
train_accuracies=[]
val_losses = []
val_accuracies = []

print(f"Starting training for {epochs} epochs...")
print("="*60)
start_time=time.time()
for epoch in range(epochs):
    model.train()
    total_loss=0
    correct=0
    total=0
    print(f"\nEPOCH {epoch+1}/{epochs}")
    print("Processing batches:")
    for batch_idx,(images,labels) in enumerate(train_loader):
        images,labels=images.to(device, non_blocking=True),labels.float().unsqueeze(1).to(device, non_blocking=True) #move data to gpu
        optimizer.zero_grad()
        outputs=model(images)
        loss=criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        predicted=(outputs>0.5).float()
        batch_correct=(predicted==labels).sum().item()
        batch_total=labels.size(0)
        correct+=batch_correct
        total+=batch_total
        total_loss+=loss.item()
        if (batch_idx+1)%2==0:
            batch_acc=100*batch_correct/batch_total
            print(f"Batch{batch_idx+1}:Loss={loss.item():.4f}")

    epoch_acc=100*correct / total
    avg_loss=total_loss/len(train_loader)
    train_losses.append(avg_loss)
    train_accuracies.append(epoch_acc)
    print(f"Epoch {epoch+1} Completed:")
    print(f"Average Loss: {avg_loss:.4f}")
    print("-" * 50)
    # VALIDATION PHASE
    model.eval()
    val_correct = 0
    val_total = 0
    val_loss_total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            predicted = (outputs > 0.5).float()
            val_correct += (predicted == labels).sum().item()
            val_total += labels.size(0)
            val_loss_total += loss.item()
    val_acc = 100 * val_correct / val_total
    val_avg_loss = val_loss_total / len(test_loader)
    val_losses.append(val_avg_loss)
    val_accuracies.append(val_acc)
    print(f"Validation: Loss={val_avg_loss:.4f}, Accuracy={val_acc:.2f}%")
    print("-"*50)
training_time=time.time()-start_time
print(f"Training completed in {training_time/60:.1f} minutes")

torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'train_accuracies': train_accuracies,
    'train_losses': train_losses,
    'val_accuracies': val_accuracies,
    'val_losses': val_losses,
    #'final_test_accuracy': accuracy,
    'epochs_trained': epochs
}, '/content/drive/MyDrive/note_project/banknote_model_complete2.pth')
