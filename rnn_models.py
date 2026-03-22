import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

print("Sequence Learning Started...")

# Dummy text dataset
data = torch.randint(0, 5000, (1000, 50))  # 1000 samples, 50 words each
labels = torch.randint(0, 2, (1000,))      # binary classification

train_loader = DataLoader(list(zip(data, labels)), batch_size=32, shuffle=True)

# Base Model Class
class BaseModel(nn.Module):
    def __init__(self, rnn_type):
        super().__init__()
        self.embedding = nn.Embedding(5000, 64)
        
        if rnn_type == "RNN":
            self.rnn = nn.RNN(64, 128, batch_first=True)
        elif rnn_type == "LSTM":
            self.rnn = nn.LSTM(64, 128, batch_first=True)
        elif rnn_type == "GRU":
            self.rnn = nn.GRU(64, 128, batch_first=True)
        
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.rnn(x)
        out = out[:, -1, :]
        return self.fc(out)

# Training function
def train_model(model, name):
    print(f"\nTraining {name}...")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 3

    for epoch in range(epochs):
        correct = 0
        total = 0
        total_loss = 0

        for x, y in train_loader:
            outputs = model(x)
            loss = criterion(outputs, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            _, pred = torch.max(outputs, 1)
            total += y.size(0)
            correct += (pred == y).sum().item()

        acc = 100 * correct / total
        print(f"{name} Epoch {epoch+1}, Loss: {total_loss:.2f}, Accuracy: {acc:.2f}%")

# Train all models
rnn_model = BaseModel("RNN")
lstm_model = BaseModel("LSTM")
gru_model = BaseModel("GRU")

train_model(rnn_model, "RNN")
train_model(lstm_model, "LSTM")
train_model(gru_model, "GRU")