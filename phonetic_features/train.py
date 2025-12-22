import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
import pickle
import time
import numpy as np
import params
import random

# =============Feature Selection=============
ALL_FEATURES = ['F0', 'F1', 'F2', 'F3', 'F4', 'Jitter', 'Shimmer']

SELECTED_FEATURES = params.SELECTED_FEATURES
MODEL_TYPE = params.MODEL_TYPE

print(f"--> Training with features: {SELECTED_FEATURES}")

FEATURE_INDICES = [ALL_FEATURES.index(f) for f in SELECTED_FEATURES]
INPUT_DIM = len(SELECTED_FEATURES)

DATA_PATH = "./data/processed/"
MODEL_SAVE_PATH = f"./model/my_model_{params.MODEL_TYPE}.pth"
print_losses = True
with_eval_f1 = False
MAX_SEQ_LEN = None

# ==========================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =============Dataset=============
class Dataset(Dataset):
    def __init__(self, pickle_path, stats_path=None, feature_indices=None, max_len=None):
        self.feature_indices = feature_indices
        self.max_len = max_len
        # Load Data
        with open(pickle_path, 'rb') as f:
            self.data = pickle.load(f)
        
        self.mean = None
        self.std = None
        
        if stats_path:
            with open(stats_path, 'rb') as f:
                full_stats = pickle.load(f)
            
            if self.feature_indices is not None:
                self.mean = full_stats['mean'][self.feature_indices]
                self.std = full_stats['std'][self.feature_indices]
            else:
                self.mean = full_stats['mean']
                self.std = full_stats['std']

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        x = item['x']  # Shape: [seq_len, 7] (Full dataset)
        y = item['y']
        sys_id = item.get('sys_id', 'Unknown')
        
        if self.feature_indices is not None:
            x = x[:, self.feature_indices] # Shape: [seq_len, len(SELECTED)]
        
        if self.max_len is not None and x.shape[0] > self.max_len:
            x = x[:self.max_len]
        
        # Normalize (using aligned stats)
        if self.mean is not None:
            x = (x - self.mean) / self.std
            
        return x, y, sys_id

def collate_fn(batch):
    sequences, labels, sys_ids = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences])
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    labels = torch.stack(labels)
    return padded_sequences, labels, lengths, sys_ids 


def get_f1(model, dataloader, device):
    model.eval()
    losses = []
    tp, tn, fp, fn = 0, 0, 0, 0
    with torch.no_grad():
        for x, y, lengths, _ in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x, lengths)
            
            loss = criterion(logits, y)
            losses.append(loss.item())
            
            preds = (torch.sigmoid(logits) >= 0.5).float()
            
            tp += ((preds == 1) & (y == 1)).sum().item()
            tn += ((preds == 0) & (y == 0)).sum().item()
            fp += ((preds == 1) & (y == 0)).sum().item()
            fn += ((preds == 0) & (y == 1)).sum().item()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    avg_loss = sum(losses) / len(losses) if losses else 0
    return f1, avg_loss
    
def get_f1_eval(model, dataloader, device):
    model.eval()
    tp, tn, fp, fn = 0, 0, 0, 0
    results = []
    with torch.no_grad():
        for x, y, lengths, sys_ids in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x, lengths)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            
            tp += ((preds == 1) & (y == 1)).sum().item()
            tn += ((preds == 0) & (y == 0)).sum().item()
            fp += ((preds == 1) & (y == 0)).sum().item()
            fn += ((preds == 0) & (y == 1)).sum().item()
            
            preds_np = preds.cpu().numpy()
            y_np = y.cpu().numpy()
            for i in range(len(preds_np)):
                results.append({
                    "System": sys_ids[i],
                    "Actual": int(y_np[i]),
                    "Prediction": int(preds_np[i]), 
                    "Logits": logits[i]
                })
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    with open("predictions/eval_predictions_" + MODEL_TYPE + ".pkl", "wb") as f:
        pickle.dump(results, f)
    return f1
    
# =============Model=============
class Audio_LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim, dropout):
        super(Audio_LSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, layer_dim, 
            batch_first=True, bidirectional=True, 
            dropout=dropout if layer_dim > 1 else 0.0
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x, lengths):
        packed_input = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, (hn, cn) = self.lstm(packed_input)
        hidden_final = torch.cat((hn[-2,:,:], hn[-1,:,:]), dim=1)
        return self.classifier(hidden_final).squeeze(1)


# =============Main=============
if __name__ == "__main__":
    set_seed(42)

    # Load Datasets with Feature Selection
    print("Loading datasets...")
    train_dataset = Dataset(DATA_PATH + "train.pkl", stats_path=DATA_PATH + "stats.pkl", feature_indices=FEATURE_INDICES, max_len=MAX_SEQ_LEN)
    dev_dataset = Dataset(DATA_PATH + "dev.pkl", stats_path=DATA_PATH + "stats.pkl", feature_indices=FEATURE_INDICES, max_len=MAX_SEQ_LEN)
    eval_dataset = Dataset(DATA_PATH + "eval.pkl", stats_path=DATA_PATH + "stats.pkl", feature_indices=FEATURE_INDICES, max_len=MAX_SEQ_LEN)
    
    # Sampler for Imbalance
    targets = [int(item['y']) for item in train_dataset.data]
    class_counts = np.bincount(targets)
    class_weights = 1. / class_counts
    sample_weights = torch.DoubleTensor([class_weights[t] for t in targets])
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    # Loaders
    train_loader = DataLoader(train_dataset, batch_size=params.BATCH_SIZE, sampler=sampler, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_dataset, batch_size=params.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    eval_loader = DataLoader(eval_dataset, batch_size=params.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} with Input Dim: {INPUT_DIM}")
    
    # Model uses the dynamic INPUT_DIM based on selection
    model = Audio_LSTM(INPUT_DIM, params.HIDDEN_DIM, params.LAYER_DIM, 1, params.DROPOUT).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params.LEARNING_RATE, weight_decay=params.WEIGHT_DECAY)

    # Training Loop
    start_time = time.time()
    train_losses = []
    dev_losses = []
    for epoch in range(params.EPOCHS):
        model.train()
        epoch_losses = []
        for x, y, lengths, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params.MAX_GRAD_NORM)
            optimizer.step()
            epoch_losses.append(loss.item())

        train_avg_loss = sum(epoch_losses) / len(epoch_losses)
        f1, dev_avg_loss = get_f1(model, dev_loader, device)
        
        train_losses.append(train_avg_loss)
        dev_losses.append(dev_avg_loss)
        
        if with_eval_f1:
            f1_eval, eval_avg_loss = get_f1(model, eval_loader, device)
            print(f'Epoch [{epoch+1}/{params.EPOCHS}], Loss: {train_avg_loss:.4f}, Dev Loss: {dev_avg_loss:.4f}, F1: {f1:.4f}, Eval F1 {f1_eval}', flush=True)
        else:
            print(f'Epoch [{epoch+1}/{params.EPOCHS}], Loss: {train_avg_loss:.4f}, Dev Loss: {dev_avg_loss:.4f}, F1: {f1:.4f}')
        
    
    if print_losses:
        line = 5
        num_lines = int(len(train_losses) / line) - 1
        start = 0
        print("TRAIN")
        for i in range(num_lines):
            print(train_losses[start:start + line])
            start = start + line
        print(train_losses[start:])
        start = 0
        print("DEV")
        for i in range(num_lines):
            print(dev_losses[start:start + line])
            start = start + line
        print(dev_losses[start:])
        
    end_time = time.time()
    minutes = int((end_time - start_time) / 60)
    
    test_f1 = get_f1_eval(model, eval_loader, device)
    print(f"Final Eval F1: {test_f1:.4f} (Time: {minutes}m)")
    
    torch.save(model.state_dict(), MODEL_SAVE_PATH)