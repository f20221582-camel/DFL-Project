import os
import io
import gzip
import time
import torch
import socket
import logging
import threading
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from datetime import datetime
from collections import deque
from EfficientNetLite.efficientnet_lite import build_efficientnet_lite

# ---------------------------
# CONFIG
# ---------------------------
RECEIVED_DIR = "received_models"
os.makedirs(RECEIVED_DIR, exist_ok=True)
MAX_FIFO_LEN = 5
SEND_PORT = 5000
RECV_PORT = 5000
BETA = 0.5
SEND_EVERY_N_EPOCHS = 5   # ✅ send model every N epochs

# ---------------------------
# BENCHMARK VARIABLES
# ---------------------------
round_counter = 0
transmission_counter = 0
training_times = []
communication_times = []
bytes_transmitted = []
reached_90 = False
start_time_total = time.time()

# ---------------------------
# LOGGING CONFIG
# ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    handlers=[
        logging.FileHandler("benchmark.log", mode="w"),
        logging.StreamHandler()
    ]
)

# ---------------------------
# SHARED MODEL STATE
# ---------------------------
class SharedModel:
    def __init__(self):
        self.lock = threading.Lock()
        self.model_fifo = deque(maxlen=MAX_FIFO_LEN)
        self.new_model_available = threading.Event()

# ---------------------------
# MODEL AVERAGING
# ---------------------------
def average_with_state_dict(model, incoming_state, beta=0.5):
    model_state = model.state_dict()
    for k in model_state.keys():
        if k in incoming_state:
            model_state[k].data.copy_(
                beta * model_state[k].data + (1 - beta) * incoming_state[k].data
            )
    model.load_state_dict(model_state)

# ---------------------------
# MODEL SENDER
# ---------------------------
def send_model_to_nodes(model, node_ips, port):
    """Compress and send model weights to other nodes."""
    global transmission_counter, communication_times, bytes_transmitted
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    compressed_data = gzip.compress(buffer.getvalue())
    data_size_mb = len(compressed_data) / (1024 * 1024)
    bytes_transmitted.append(data_size_mb)

    for ip in node_ips:
        try:
            start_time = time.time()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect((ip, port))
                s.sendall(compressed_data)
                s.shutdown(socket.SHUT_WR)
            elapsed = time.time() - start_time
            communication_times.append(elapsed)
            transmission_counter += 1
            logging.info(
                f"Model sent to {ip} | "
                f"Time per communication: {elapsed:.2f}s | "
                f"Size: {data_size_mb:.2f} MB"
            )
        except Exception as e:
            logging.warning(f"Failed to send model to {ip}: {e}")

# ---------------------------
# MODEL RECEIVER THREAD
# ---------------------------
def connectivity_thread(shared_model, host_ip="0.0.0.0", port=5000):
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((host_ip, port))
    server_socket.listen(5)
    logging.info(f"Listening for incoming models on {host_ip}:{port}")

    while True:
        conn, addr = server_socket.accept()
        logging.info(f"Received model from {addr}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        model_path = os.path.join(RECEIVED_DIR, f"model_{timestamp}.pth.gz")

        try:
            with open(model_path, "wb") as f:
                while True:
                    data = conn.recv(4096)
                    if not data:
                        break
                    f.write(data)
            conn.close()
            logging.info(f"Model saved to {model_path}")

            with shared_model.lock:
                shared_model.model_fifo.append(model_path)
                if len(shared_model.model_fifo) > MAX_FIFO_LEN:
                    old_model = shared_model.model_fifo.popleft()
                    os.remove(old_model)
                    logging.info(f"Removed oldest model file: {old_model}")

            shared_model.new_model_available.set()

        except Exception as e:
            logging.warning(f"Error receiving model: {e}")
            conn.close()

# ---------------------------
# TRAINING LOOP THREAD
# ---------------------------
def computing_thread(shared_model, node_ips, device):
    global round_counter, reached_90
    
    # Use ImageNet normalization and resize for MobileNet
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    WEIGHTS_FILE = "efficientnet_lite0.pth"

    transform_train = transforms.Compose([
        transforms.Resize(232),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    transform_test = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_dataset = datasets.CIFAR10(root="./data", train=True,
                                     download=True, transform=transform_train)
    val_dataset = datasets.CIFAR10(root="./data", train=False,
                                   download=True, transform=transform_test)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=50, shuffle=False)

    logging.info("Loading EfficientNet-Lite0 from RangiLyu repository...")
    model = build_efficientnet_lite('efficientnet_lite0', 1000)
    
    # Load Pretrained Weights (Important for this specific repo)
    if os.path.exists(WEIGHTS_FILE):
        logging.info(f"Loading pretrained weights from {WEIGHTS_FILE}")
        state_dict = torch.load(WEIGHTS_FILE, map_location=device)
        
        # The repo weights might have a 'state_dict' key or be the dict itself
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
            
        # Load weights (strict=False to ignore size mismatch if you modified head already, 
        # but here we load 1000-class weights into 1000-class model first)
        model.load_state_dict(state_dict, strict=True)
    else:
        logging.warning("Pretrained weights not found! Training from scratch.")

    # Modify the classifier (fc) for CIFAR-10 (10 classes)
    # RangiLyu's implementation usually names the final layer 'fc'
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 10)

    model = model.to(device)
    
    optimizer = optim.SGD(model.parameters(), lr=0.01,
                          momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")

    while True:
        round_counter += 1
        start_time = time.time()

        model.train()
        epoch_loss = 0.0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        elapsed = time.time() - start_time
        training_times.append(elapsed)
        logging.info(f"Round {round_counter}: Avg Loss={avg_loss:.4f}, "
                     f"Time per training round={elapsed:.2f}s")

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        accuracy = 100 * correct / total
        logging.info(f"Validation Accuracy: {accuracy:.2f}%")

        # Reached 90%?
        if not reached_90 and accuracy >= 90.0:
            total_training_time = sum(training_times)
            total_comm_time = sum(communication_times)
            logging.info(
                f"🎯 Reached 90% accuracy after {round_counter} rounds\n"
                f"Total training time: {total_training_time:.2f}s\n"
                f"Total communication time: {total_comm_time:.2f}s"
            )
            reached_90 = True

        # Send model every N epochs
        # if round_counter % SEND_EVERY_N_EPOCHS == 0:
        #     logging.info(f"📡 Sending model after {SEND_EVERY_N_EPOCHS} rounds...")
        #     send_model_to_nodes(model, node_ips, SEND_PORT)

        # Check FIFO for new models
        if shared_model.model_fifo:
            with shared_model.lock:
                incoming_path = shared_model.model_fifo.popleft()

            logging.info(f"Averaging with model: {incoming_path}")
            try:
                with gzip.open(incoming_path, "rb") as f:
                    state_dict = torch.load(f, map_location=device)
                average_with_state_dict(model, state_dict, beta=BETA)
                os.remove(incoming_path)
                logging.info(f"Finished averaging with {incoming_path}")
            except Exception as e:
                logging.warning(f"Failed to average with {incoming_path}: {e}")

            shared_model.new_model_available.clear()

# ---------------------------
# MAIN
# ---------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shared_model = SharedModel()

    node_ips = ['192.168.100.2']  # peer nodes

    threading.Thread(
        target=connectivity_thread,
        args=(shared_model, "0.0.0.0", RECV_PORT),
        daemon=True
    ).start()

    computing_thread(shared_model, node_ips, device)
