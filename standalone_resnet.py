import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
import time
from tqdm import tqdm
import subprocess
import os
import re

# --- CONFIGURATION ---
BATCH_SIZE = 64
LEARNING_RATE = 0.01 
EPOCHS = 25  
LOG_FILE = "resnet_power.txt"
# ---------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Starting Standalone ResNet18 Training on {device} for {EPOCHS} epochs...")

# ==========================================
# 1. START THE BACKGROUND POWER LOGGER
# ==========================================
# Remove old log file if it exists so we don't mix data
if os.path.exists(LOG_FILE):
    os.remove(LOG_FILE)

print("Starting tegrastats power logger in the background...")
# Launches tegrastats silently
power_process = subprocess.Popen(["tegrastats", "--interval", "1000", "--logfile", LOG_FILE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# 2. Model Setup
model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 10) 
model = model.to(device)

optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)
criterion = nn.CrossEntropyLoss()

# 3. Data Preparation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True)

# 4. Training Loop
start_time = time.time()

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    pbar = tqdm(trainloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    
    for i, (inputs, labels) in enumerate(pbar):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        current_avg_loss = running_loss / (i + 1)
        pbar.set_description(f"Epoch {epoch+1}/{EPOCHS} | Loss: {current_avg_loss:.4f}")

    epoch_duration = time.time() - start_time
    print(f"Epoch {epoch+1} completed. Avg Loss: {current_avg_loss:.4f} | Total Time Elapsed: {epoch_duration:.2f}s")
    torch.save(model.state_dict(), "standalone_resnet_25_epochs.pth")

total_time_seconds = time.time() - start_time

# ==========================================
# 5. STOP LOGGER & CALCULATE ENERGY
# ==========================================
print("\nStopping power logger and calculating energy...")
power_process.terminate() # Kill the background tegrastats process
power_process.wait()      # Wait a fraction of a second for it to close properly

try:
    with open(LOG_FILE, 'r') as f:
        log_data = f.read()

    # Regex to find VDD_IN (Total Board Power in milliwatts)
    matches = re.findall(r'(?:VDD_IN|POM_5V_IN)\s*(\d+)/\d+', log_data)

    if not matches:
        power_report = "Error: Could not parse power data from log."
    else:
        power_readings_mw = [int(m) for m in matches]
        avg_power_w = (sum(power_readings_mw) / len(power_readings_mw)) / 1000.0
        total_energy_joules = avg_power_w * total_time_seconds
        
        power_report = (f"Average Power:     {avg_power_w:.2f} Watts\n"
                        f"Total Energy used: {total_energy_joules:.2f} Joules")
except Exception as e:
    power_report = f"Error calculating energy: {e}"

# --- FINAL OUTPUT ---
print(f"\n==================================================")
print(f">>> TRAINING COMPLETE! ({EPOCHS} Epochs) <<<")
print(f">>> FINAL TOTAL TIME: {total_time_seconds:.2f} seconds")
print(f"--------------------------------------------------")
print(power_report)
print(f"--------------------------------------------------")
print(f">>> Model saved as 'standalone_resnet_25_epochs.pth'")
print(f"==================================================\n")
