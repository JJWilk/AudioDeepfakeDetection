import optuna
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
import pickle
import numpy as np
import random
import time
import os

# ===============Hyperparameters===========================
MODEL_TYPE = "combined"

DATA_PATH = "./data/processed/"
MODEL_SAVE_PATH = f"./model/best_optuna_model_{MODEL_TYPE}.pth"
PREDICTION_SAVE_PATH = f"./predictions/eval_predictions_optuna_{MODEL_TYPE}.pkl"

# Feature Selection
ALL_FEATURES = ['F0', 'F1', 'F2', 'F3', 'F4', 'Jitter', 'Shimmer']
SELECTED_FEATURES = ['F0', 'F1', 'F2', 'F3', 'Jitter', 'Shimmer']

# Optimization Config
DATA_SUBSAMPLE_FRAC = 1.0 
MAX_SEQ_LEN = 300       
MAX_EPOCHS_PER_TRIAL = 40
SEED = 42                
NUM_TRIALS = 30

FEATURE_INDICES = [ALL_FEATURES.index(f) for f in SELECTED_FEATURES]
INPUT_DIM = len(SELECTED_FEATURES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- GLOBAL TRACKER FOR BEST MODEL ---
BEST_F1 = 0.0

print(f"--> Tuning with features: {SELECTED_FEATURES}")
print(f"--> Using {DATA_SUBSAMPLE_FRAC*100}% of data")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =======Dataset (Updated to return sys_id)=======
class Dataset(Dataset):
    def __init__(self, data_list, stats_path=None, feature_indices=None, max_len=None):
        self.data = data_list
        self.feature_indices = feature_indices
        self.max_len = max_len
        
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
        x = item['x']
        y = item['y']
        # FIX: Get System ID
        sys_id = item.get('sys_id', 'Unknown')
        
        if self.feature_indices is not None:
            x = x[:, self.feature_indices]
            
        if self.max_len is not None and x.shape[0] > self.max_len:
            x = x[:self.max_len]
        
        if self.mean is not None:
            x = (x - self.mean) / self.std
            
        return x, y, sys_id

def collate_fn(batch):
    sequences, labels, sys_ids = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences])
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    labels = torch.stack(labels)
    # FIX: Return sys_ids
    return padded_sequences, labels, lengths, sys_ids

# ==========================================
# 4. GLOBAL DATA LOADING
# ==========================================
def load_and_subsample():
    print("Loading pickle data into RAM...")
    with open(DATA_PATH + "train.pkl", "rb") as f:
        full_train = pickle.load(f)
    with open(DATA_PATH + "eval.pkl", "rb") as f:
        full_dev = pickle.load(f)
    with open(DATA_PATH + "eval.pkl", "rb") as f:
        full_eval = pickle.load(f)
        
    print('with eval as dev')
        
    if DATA_SUBSAMPLE_FRAC < 1.0:
        random.seed(SEED) 
        train_subset = random.sample(full_train, int(len(full_train) * DATA_SUBSAMPLE_FRAC))
        dev_subset = random.sample(full_dev, int(len(full_dev) * DATA_SUBSAMPLE_FRAC))
    else:
        train_subset = full_train
        dev_subset = full_dev
        
    train_ds = Dataset(train_subset, stats_path=DATA_PATH+"stats.pkl", feature_indices=FEATURE_INDICES, max_len=MAX_SEQ_LEN)
    dev_ds = Dataset(dev_subset, stats_path=DATA_PATH+"stats.pkl", feature_indices=FEATURE_INDICES, max_len=MAX_SEQ_LEN)
    eval_ds = Dataset(full_eval, stats_path=DATA_PATH+"stats.pkl", feature_indices=FEATURE_INDICES, max_len=MAX_SEQ_LEN)
    
    print("Calculating sampler weights...")
    targets = [int(item['y']) for item in train_subset]
    class_counts = np.bincount(targets)
    class_weights = 1. / (class_counts + 1e-6)
    sample_weights = torch.DoubleTensor([class_weights[t] for t in targets])
    
    return train_ds, dev_ds, eval_ds, sample_weights

# Execute Load
set_seed(SEED)
train_dataset, dev_dataset, eval_dataset, SAMPLER_WEIGHTS = load_and_subsample()

# ==========================================
# 5. MODEL CLASS
# ==========================================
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

# ==========================================
# 6. HELPERS FOR EVAL
# ==========================================
def save_eval_predictions(model, dataloader, device, save_path):
    """Generates predictions and saves them to a pickle file."""
    model.eval()
    results = []
    print("Generating predictions for best model...")
    with torch.no_grad():
        for x, y, lengths, sys_ids in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x, lengths)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            
            preds_np = preds.cpu().numpy()
            y_np = y.cpu().numpy()
            logits_np = logits.cpu().numpy()
            
            for i in range(len(preds_np)):
                results.append({
                    "System": sys_ids[i],
                    "Actual": int(y_np[i]),
                    "Prediction": int(preds_np[i]), 
                    "Logits": float(logits_np[i])
                })
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Predictions saved to {save_path}")

# ==========================================
# 7. OPTUNA OBJECTIVE
# ==========================================
def objective(trial):
    global BEST_F1 # Access global variable
    
    # --- Hyperparameters ---
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
    layer_dim = trial.suggest_int("layer_dim", 1, 3)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    max_grad_norm = trial.suggest_categorical("max_grad_norm", [1.0, 5.0])
    weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-3)
    
    # --- Loaders ---
    sampler = WeightedRandomSampler(SAMPLER_WEIGHTS, len(SAMPLER_WEIGHTS))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, collate_fn=collate_fn, num_workers=0)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
    
    # --- Model ---
    model = Audio_LSTM(INPUT_DIM, hidden_dim, layer_dim, 1, dropout).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # --- Training Loop ---
    for epoch in range(MAX_EPOCHS_PER_TRIAL):
        model.train()
        for x, y, lengths, _ in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        # --- Validation ---
        model.eval()
        tp, tn, fp, fn = 0, 0, 0, 0
        with torch.no_grad():
            for x, y, lengths, _ in dev_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x, lengths)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                
                tp += ((preds == 1) & (y == 1)).sum().item()
                fp += ((preds == 1) & (y == 0)).sum().item()
                fn += ((preds == 0) & (y == 1)).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # --- SAVE BEST MODEL LOGIC ---
        # If this specific epoch in this specific trial is the best we've ever seen
        if f1 > BEST_F1:
            BEST_F1 = f1
            print(f"New Best F1 found: {BEST_F1:.4f} (Trial {trial.number}, Epoch {epoch})")
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

        # --- Pruning ---
        trial.report(f1, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return f1

# ==========================================
# 8. RUN OPTIMIZATION
# ==========================================
if __name__ == "__main__":
    start = time.time()
    set_seed(SEED)
    
    # Pruner
    pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=MAX_EPOCHS_PER_TRIAL, reduction_factor=3)
    sampler = optuna.samplers.TPESampler(seed=SEED)
    
    study = optuna.create_study(direction="maximize", pruner=pruner, sampler=sampler)
    
    print("Starting optimization...")
    study.optimize(objective, n_trials=NUM_TRIALS) 

    print("\n" + "="*40)
    print("Hyperparameter Tuning Complete")
    print("="*40)
    print("Best trial:")
    trial = study.best_trial
    print(f"  Value (F1 Score): {trial.value}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")
        
    # --- FINAL: Evaluate Best Model ---
    # We load the weights saved during the loop (which might be from an early epoch of the best trial)
    # Re-initialize model architecture with best params
    best_params = trial.params
    best_model = Audio_LSTM(
        INPUT_DIM, 
        best_params['hidden_dim'], 
        best_params['layer_dim'], 
        1, 
        best_params['dropout']
    ).to(DEVICE)
    
    print(f"\nLoading best model from {MODEL_SAVE_PATH}...")
    best_model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    
    # Create Eval Loader
    eval_loader = DataLoader(eval_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
    
    # Save Predictions
    save_eval_predictions(best_model, eval_loader, DEVICE, PREDICTION_SAVE_PATH)
    
    end = time.time()
    print(f"Total time taken: {end-start:.2f}s")