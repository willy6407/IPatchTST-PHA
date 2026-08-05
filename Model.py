import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from math import sqrt
import copy, time, os, warnings, random
from matplotlib import pyplot as plt
import pandas as pd 
from torch import optim
import torch.utils.data as Data
from types import SimpleNamespace
from sklearn.preprocessing import MinMaxScaler
import argparse
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score
import datetime
from typing import Dict, List, Tuple, Union
from einops import rearrange, repeat
import torch.nn.init as init
import math
import hashlib
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks
from EncDec_Layer import  Encoder, EncoderLayer, ConvLayer
from Embed_layer import  PatchEmbedding
from Attention_Layer import HybridFusedAttention, AttentionLayer
import seaborn as sns
from ACI_CPTC import *
from matplotlib.patches import Rectangle, ConnectionPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PyEMD import EMD

### Set random seed for reproducibility.
np.random.seed(93); random.seed(93); warnings.filterwarnings("ignore"); torch.manual_seed(93)
plt.rcParams["font.family"] = "Times New Roman"
    
if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    device= "cuda" if torch.cuda.is_available() else "cpu"
    
full_data = pd.read_csv('C:/Users/MA201-202101/Desktop/POSTDOC APPLICATION/Second-paper/GitHub/dataset/Other_Renewables_2024-0620255.csv').dropna()
full_data.columns
d=30

training_set_split = int(len(full_data) *(len(full_data)-24*d)/len(full_data))
PRED_LEN = 1  # prediction step
test_ratio = (len(full_data)-(training_set_split-(PRED_LEN-1)))/len(full_data)

# I/O switches
SAVE_CHECKPOINTS = False   # do not write .pth files
SAVE_RESULTS = False       # do not write CSV/plots

# ====================== Configuration ======================
class Config:
    # Main Control
    LOAD_MODEL = False  # True: load our trained model, False: train YOUR NEW model
    DATASET = 'DataA'  # 'DataA' or 'DataB'
    PRED_LEN = 1   

    # Data Paths
    DataA_PATH = 'C:/Users/MA201-202101/Desktop/POSTDOC APPLICATION/Second-paper/GitHub/dataset/Other_Renewables_2024-0620255.csv'
    DataB_PATH = 'C:/Users/MA201-202101/Desktop/POSTDOC APPLICATION/Second-paper/GitHub/dataset/Other_Renewables_2024-0620255.csv'
    DataA_PRED_START = training_set_split-PRED_LEN + 1 #### no. days
    DataB_PRED_START = training_set_split-PRED_LEN + 1 #### no. days 
    
    # Model Architecture
    if DATASET == 'DataA':
        SEQ_LEN = 12
    else:
        SEQ_LEN = 12
    LABEL_LEN = 12
    ENC_IN = 6
    DEC_IN = 6
    D_LAYER = 2
    D_MODEL = 128
    N_HEADS = 4
    E_LAYERS = 2
    D_FF = 256
    DROPOUT = 0.11
    C_OUT = 6
    C_IN  = 6
    
    # Training
    if DATASET == 'DataA':
        LEARNING_RATE = 0.0001
    else:
        LEARNING_RATE = 0.0001
    BATCH_SIZE = 64
    TRAIN_EPOCHS = 50
    PATIENCE = 10
    
    # System
    USE_GPU = torch.cuda.is_available()
    GPU_ID = 0
    CHECKPOINT_DIR = './checkpoints/'
    RESULTS_DIR = './results/'
    
    # Fixed
    TARGET = 'mw'  ##hydro
    KERNEL_SIZE = 5
    ACTIVATION = 'relu'
    USE_NORM = True
    INVERSE = True
    NUM_WORKERS = 0

    USE_ACI = False   ### ACI is used if True, and False for CPTC
    PI_ALPHA = 0.1          # target miscoverage => 90% interval
    ACI_GAMMA = 0.01        # adaptation step size
    ACI_WARMUP = 100        # minimum calibration points before adaptive updates
    ACI_UPDATE_METHOD = "Simple"   # "Simple" or "Momentum"
    ACI_MOMENTUM_BW = 0.95
    
    CAUSAL_ICEEMDAN = True
    ICEEMDAN_WINDOW_MODE = "rolling"   # "expanding" or "rolling"
    ICEEMDAN_ROLLING_HISTORY = 720      
    ICEEMDAN_MIN_HISTORY = 96
    ICEEMDAN_N_IMFS = 2
    ICEEMDAN_ENSEMBLES = 50
    ICEEMDAN_NOISE_STD = 0.2
    ICEEMDAN_MAX_SIFTING = 1000
    ICEEMDAN_SIFT_TOL = 0.05
    ICEEMDAN_SEED = 93
    ICEEMDAN_CACHE_DIR = "./iceemdan_causal_cache"
 
class ICEEMDAN1D:
    """Deterministic one-dimensional ICEEMDAN implementation.

    The algorithm follows the slice of ICEEMDAN needed by this study:
    adaptive noise is introduced through EMD modes of white-noise
    realizations, an ensemble local mean is computed at every stage, and
    each IMF is obtained as the difference between consecutive residues.

    """

    def __init__(self, ensembles=50, noise_std=0.2, max_sifting=1000,
                 sift_tol=0.05, seed=93):
        self.ensembles = int(ensembles)
        self.noise_std = float(noise_std)
        self.max_sifting = int(max_sifting)
        self.sift_tol = float(sift_tol)
        self.seed = int(seed)

    @staticmethod
    def _extrema_indices(x):
        maxima, _ = find_peaks(x)
        minima, _ = find_peaks(-x)
        return maxima.astype(int), minima.astype(int)

    @staticmethod
    def _extend_extrema(indices, values, n):
        """Add endpoints for stable cubic-spline envelopes."""
        idx = np.asarray(indices, dtype=int)
        vals = np.asarray(values, dtype=float)
        if idx.size == 0:
            return np.array([0, n - 1]), np.array([vals[0] if vals.size else 0.0,
                                                   vals[-1] if vals.size else 0.0])
        if idx[0] != 0:
            idx = np.r_[0, idx]
            vals = np.r_[vals[0], vals]
        if idx[-1] != n - 1:
            idx = np.r_[idx, n - 1]
            vals = np.r_[vals, vals[-1]]
        idx, unique_pos = np.unique(idx, return_index=True)
        vals = vals[unique_pos]
        return idx, vals

    def _local_mean(self, x):
        x = np.asarray(x, dtype=float)
        n = x.size
        maxima, minima = self._extrema_indices(x)
        if maxima.size < 1 or minima.size < 1:
            return x.copy()

        max_idx, max_val = self._extend_extrema(maxima, x[maxima], n)
        min_idx, min_val = self._extend_extrema(minima, x[minima], n)
        t = np.arange(n, dtype=float)

        kind_max = 'natural' if max_idx.size >= 3 else 'linear'
        kind_min = 'natural' if min_idx.size >= 3 else 'linear'
        if kind_max == 'natural':
            upper = CubicSpline(max_idx, max_val, bc_type='natural')(t)
        else:
            upper = np.interp(t, max_idx, max_val)
        if kind_min == 'natural':
            lower = CubicSpline(min_idx, min_val, bc_type='natural')(t)
        else:
            lower = np.interp(t, min_idx, min_val)
        return 0.5 * (upper + lower)

    @staticmethod
    def _zero_crossings(x):
        return int(np.sum(x[:-1] * x[1:] < 0))

    def _extract_imf(self, signal):
        h = np.asarray(signal, dtype=float).copy()
        eps = 1e-12
        for _ in range(self.max_sifting):
            maxima, minima = self._extrema_indices(h)
            if maxima.size < 2 or minima.size < 2:
                break
            mean_env = self._local_mean(h)
            h_new = h - mean_env
            sd = np.sum((h - h_new) ** 2) / (np.sum(h ** 2) + eps)
            extrema_count = maxima.size + minima.size
            zero_count = self._zero_crossings(h_new)
            h = h_new
            if sd < self.sift_tol and abs(extrema_count - zero_count) <= 1:
                break
        return h

    def _emd(self, signal, max_imfs):
        residual = np.asarray(signal, dtype=float).copy()
        modes = []
        for _ in range(int(max_imfs)):
            maxima, minima = self._extrema_indices(residual)
            if maxima.size < 2 or minima.size < 2:
                break
            imf = self._extract_imf(residual)
            if np.std(imf) < 1e-12:
                break
            modes.append(imf)
            residual = residual - imf
        return modes, residual

    def decompose(self, signal, n_imfs=2, origin=0):
        x = np.asarray(signal, dtype=float).reshape(-1)
        if x.size < 8:
            raise ValueError('ICEEMDAN requires at least 8 historical observations.')
        if not np.all(np.isfinite(x)):
            raise ValueError('ICEEMDAN input contains NaN or infinite values.')

        n_imfs = int(n_imfs)
        rng = np.random.default_rng(self.seed + int(origin))
        noises = rng.standard_normal((self.ensembles, x.size))
        noises = noises / (noises.std(axis=1, keepdims=True) + 1e-12)

        # Precompute EMD modes of every noise realization.
        noise_modes = []
        for noise in noises:
            modes, _ = self._emd(noise, max_imfs=n_imfs)
            padded = []
            for k in range(n_imfs):
                padded.append(modes[k] if k < len(modes) else np.zeros_like(noise))
            noise_modes.append(padded)

        residues = [x.copy()]
        imfs = []
        for k in range(n_imfs):
            current = residues[-1]
            current_std = np.std(current) + 1e-12
            local_means = []
            for i in range(self.ensembles):
                nk = noise_modes[i][k]
                nk_std = np.std(nk)
                adaptive_noise = np.zeros_like(nk) if nk_std < 1e-12 else nk / nk_std
                perturbed = current + self.noise_std * current_std * adaptive_noise
                local_means.append(self._local_mean(perturbed))
            next_residue = np.mean(local_means, axis=0)
            imf = current - next_residue
            imfs.append(imf)
            residues.append(next_residue)

        return np.asarray(imfs, dtype=np.float32), residues[-1].astype(np.float32)


class CausalICEEMDANDataset(Dataset):
    """Walk-forward dataset with strictly causal ICEEMDAN decomposition.

    For forecast origin ``t``, decomposition uses only ``target[:t]`` in
    expanding mode, or only the latest historical window ending at ``t-1``
    in rolling mode. The target at ``t`` and all later values are excluded.
    """

    PRECOMPUTED_DECOMP_COLUMNS = {'imf1', 'imf2', 'imf3', 'residual'}

    def __init__(self, data_path: str, mode: str = 'train', seq_len: int = 24,
                 pred_len: int = 1, target: str = 'Wind',
                 split_ratios: List[float] = [(1 - test_ratio), test_ratio],
                 pred_start_point: int = 12384, label_len: int = 1,
                 val_ratio: float = 0.10, config=None):
        super().__init__()
        if mode not in {'train', 'val', 'test', 'pred'}:
            raise ValueError("mode must be 'train', 'val', 'test', or 'pred'.")

        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.label_len = int(label_len)
        self.target = target
        self.mode = mode
        self.pred_start_point = int(pred_start_point)
        self.val_ratio = float(val_ratio)
        self.config = config if config is not None else Config

        self.window_mode = str(self.config.ICEEMDAN_WINDOW_MODE).lower()
        if self.window_mode not in {'expanding', 'rolling'}:
            raise ValueError('ICEEMDAN_WINDOW_MODE must be expanding or rolling.')
        self.rolling_history = int(self.config.ICEEMDAN_ROLLING_HISTORY)
        self.min_history = max(int(self.config.ICEEMDAN_MIN_HISTORY), self.seq_len)
        self.n_imfs = int(self.config.ICEEMDAN_N_IMFS)
        self.cache_dir = self.config.ICEEMDAN_CACHE_DIR
        os.makedirs(self.cache_dir, exist_ok=True)

        self.decomposer = ICEEMDAN1D(
            ensembles=self.config.ICEEMDAN_ENSEMBLES,
            noise_std=self.config.ICEEMDAN_NOISE_STD,
            max_sifting=self.config.ICEEMDAN_MAX_SIFTING,
            sift_tol=self.config.ICEEMDAN_SIFT_TOL,
            seed=self.config.ICEEMDAN_SEED,
        )

        self.raw_data = pd.read_csv(data_path).dropna().reset_index(drop=True)
        self.data_path = data_path
        self._prepare_data()
        self._prepare_split(split_ratios)
        self._fit_scalers()
        self._build_origins()
        self._memory_cache = {}

    def _prepare_data(self):
        if self.target not in self.raw_data.columns or 'Time' not in self.raw_data.columns:
            raise ValueError(f"CSV must contain 'Time' and target '{self.target}'.")

        drop_cols = [c for c in self.raw_data.columns
                     if c.lower() in self.PRECOMPUTED_DECOMP_COLUMNS]
        if drop_cols:
            print(f'[Causal ICEEMDAN] Ignoring precomputed columns: {drop_cols}')
            self.raw_data = self.raw_data.drop(columns=drop_cols)

        columns = [c for c in self.raw_data.columns if c not in {'Time', self.target}]

        if self.config.DATASET == 'DataA':
            remove_cols = {'temp', 'windspeed', 'winddir', 'cloudcover','solarradiation', 'solarenergy','trend', 'seasonal'}
     
        # Dataset-B
        else:  
            remove_cols = {'temp', 'windspeed', 'winddir', 'dew','precip', 'solarradiation', 'solarenergy','trend', 'seasonal'}
        columns = [c for c in columns if c not in remove_cols]

        self.exogenous_names = columns
        self.decomposition_names = [f'IMF{i + 1}' for i in range(self.n_imfs)] + ['Residual']
        self.feature_names = self.exogenous_names + self.decomposition_names  
        self.exogenous_values = self.raw_data[self.exogenous_names].to_numpy(dtype=np.float64)
        self.target_values_1d = self.raw_data[self.target].to_numpy(dtype=np.float64)
        self.target_values = self.target_values_1d.reshape(-1, 1)
        self.timestamps = self.raw_data[['Time']].to_numpy(dtype=np.float64)

    def _prepare_split(self, ratios):
        total_len = len(self.raw_data)
        self.train_region_end = int(total_len * float(ratios[0]))
        val_len = max(1, int(self.train_region_end * self.val_ratio))
        self.fit_train_end = self.train_region_end - val_len

        if self.mode == 'train':
            first = self.min_history
            last_exclusive = self.fit_train_end - self.pred_len + 1
        elif self.mode == 'val':
            first = self.fit_train_end
            last_exclusive = self.train_region_end - self.pred_len + 1
        elif self.mode == 'test':
            first = self.train_region_end
            last_exclusive = total_len - self.pred_len + 1
        else:
            first = max(self.pred_start_point, self.train_region_end)
            last_exclusive = total_len - self.pred_len + 1

        self.first_origin = max(first, self.min_history, self.seq_len, self.label_len)
        self.last_origin_exclusive = last_exclusive
        if self.last_origin_exclusive <= self.first_origin:
            raise ValueError(f'No valid {self.mode} origins: first={self.first_origin}, '
                             f'last={self.last_origin_exclusive}.')

    def _fit_scalers(self):
        # All normalization parameters are estimated using fit-training data only.
        self.feature_scaler = MinMaxScaler()
        self.target_scaler = MinMaxScaler()
        self.time_scaler = MinMaxScaler()
        self.feature_scaler.fit(self.exogenous_values[:self.fit_train_end])
        self.target_scaler.fit(self.target_values[:self.fit_train_end])
        self.time_scaler.fit(self.timestamps[:self.fit_train_end])

        self.exogenous_scaled = self.feature_scaler.transform(self.exogenous_values).astype(np.float32)
        self.target_scaled = self.target_scaler.transform(self.target_values).astype(np.float32)
        self.time_scaled = self.time_scaler.transform(self.timestamps).astype(np.float32)

        tmin = float(self.target_scaler.data_min_[0])
        tmax = float(self.target_scaler.data_max_[0])
        self.target_min = tmin
        self.target_range = max(tmax - tmin, 1e-12)

    def _build_origins(self):
        self.origins = np.arange(self.first_origin, self.last_origin_exclusive, dtype=int)

    def _history_bounds(self, origin):
        if self.window_mode == 'expanding':
            start = 0
        else:
            start = max(0, origin - self.rolling_history)
        return start, origin  # origin is excluded by Python slicing

    def _cache_path(self, origin):
        dataset_key = hashlib.sha1(os.path.abspath(self.data_path).encode()).hexdigest()[:12]
        filename = (f'{dataset_key}_origin{origin}_{self.window_mode}'
                    f'_hist{self.rolling_history}_imf{self.n_imfs}'
                    f'_ens{self.config.ICEEMDAN_ENSEMBLES}'
                    f'_noise{self.config.ICEEMDAN_NOISE_STD}.npz')
        return os.path.join(self.cache_dir, filename)

    def _causal_decomposition(self, origin):
        if origin in self._memory_cache:
            return self._memory_cache[origin]
        path = self._cache_path(origin)
        if os.path.exists(path):
            z = np.load(path)
            result = (z['imfs'].astype(np.float32), z['residual'].astype(np.float32),
                      int(z['history_start']))
            self._memory_cache[origin] = result
            return result

        history_start, history_end = self._history_bounds(origin)
        historical_target = self.target_values_1d[history_start:history_end]
        if history_end != origin or historical_target.size == 0:
            raise RuntimeError('Invalid causal history boundaries.')

        imfs, residual = self.decomposer.decompose(
            historical_target, n_imfs=self.n_imfs, origin=origin
        )
        np.savez_compressed(path, imfs=imfs, residual=residual,
                            history_start=np.array(history_start),
                            history_end=np.array(history_end),
                            forecast_origin=np.array(origin))
        result = (imfs, residual, history_start)
        self._memory_cache[origin] = result
        return result

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        origin = int(self.origins[index])
        input_start, input_end = origin - self.seq_len, origin
        y_start, y_end = origin - self.label_len, origin + self.pred_len

        imfs, residual, history_start = self._causal_decomposition(origin)
        local_start = input_start - history_start
        local_end = input_end - history_start
        if local_start < 0:
            raise RuntimeError('ICEEMDAN history does not cover the complete input window.')

        imf_window = imfs[:, local_start:local_end].T
        residual_window = residual[local_start:local_end].reshape(-1, 1)
        if imf_window.shape != (self.seq_len, self.n_imfs):
            raise RuntimeError(f'Unexpected causal IMF shape: {imf_window.shape}')

        imf_scaled = (imf_window / self.target_range).astype(np.float32)
        residual_scaled = ((residual_window - self.target_min) / self.target_range).astype(np.float32)
        
        seq_x = np.concatenate([
            self.exogenous_scaled[input_start:input_end],
            imf_scaled,
            residual_scaled,
        ], axis=1).astype(np.float32)
     
        seq_y = np.zeros((self.label_len + self.pred_len, seq_x.shape[1]), dtype=np.float32)
        seq_y[:self.label_len] = seq_x[-self.label_len:]
        seq_y[self.label_len:, -1] = self.target_scaled[origin:origin + self.pred_len, 0]

        seq_x_mark = self.time_scaled[input_start:input_end]
        seq_y_mark = self.time_scaled[y_start:y_end]
        return (torch.from_numpy(seq_x), torch.from_numpy(seq_y),
                torch.from_numpy(seq_x_mark), torch.from_numpy(seq_y_mark))
    
    def plot_decomposition(self, index=-1):
        
        if len(self.origins) == 0:
            raise RuntimeError('No valid forecast origins are available for plotting.')
    
        index = int(index)
        if index < 0:
            index += len(self.origins)
        if index < 0 or index >= len(self.origins):
            raise IndexError(f'index={index} is outside the valid range 0 to {len(self.origins) - 1}.')
    
        origin = int(self.origins[index])
        imfs, residual, history_start = self._causal_decomposition(origin)
        history_end = origin
    
        original = self.target_values_1d[history_start:history_end]
        time_axis = self.raw_data['Time'].iloc[history_start:history_end].to_numpy()
    
        if imfs.shape[1] != original.size or residual.size != original.size:
            raise RuntimeError('The decomposition components and original signal have inconsistent lengths.')

        components = [imfs[i] for i in range(self.n_imfs)] + [residual]
        n_panels = 1 + len(components)
    
        fig, axes = plt.subplots(
            n_panels,
            1,
            figsize=(6, 6), ##* n_panels
            sharex=True,
            constrained_layout=True,
            dpi=300
        )
        axes = np.atleast_1d(axes)
    
        axes[0].plot(time_axis, original, linewidth=1.5, color="red")
        axes[0].set_ylabel("Dataset-A (MW)", fontsize=15)
        axes[0].tick_params(axis='y', labelsize=14)
    
        for ax, component, name in zip(
                axes[1:], components, self.decomposition_names):
            ax.plot(time_axis, component, linewidth=1.5, color="black")
            ax.set_ylabel(name, fontsize=16)
            ax.tick_params(axis='y', labelsize=14)
            # ax.grid(True, alpha=0.3)
    
        axes[-1].set_xlabel('Time step (unit = hourly)', fontsize=16)
        plt.xticks(fontsize= 15)
        plt.tight_layout()
        plt.show()

        return fig, axes
    
    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(np.asarray(data).reshape(-1, 1))
    
def audit_causal_iceemdan(dataset, checks=8):
    """Print and verify the exact historical range used at test origins."""
    positions = np.unique(np.linspace(0, len(dataset) - 1,
                                      min(checks, len(dataset)), dtype=int))
    print('\n===== Strict causal ICEEMDAN audit =====')
    for pos in positions:
        origin = int(dataset.origins[pos])
        start, end = dataset._history_bounds(origin)
        assert end == origin
        assert end - 1 < origin
        print(f'origin={origin}: decomposition uses target[{start}:{end}] '
              f'(last available index={end - 1}); target starts at {origin}')
    print('Audit passed: no current or future target enters decomposition.')
    print('=========================================\n')

    ### Backward-compatible alias used by the remainder of the script.
FCDataset = CausalICEEMDANDataset


class GatedResidualNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.elu = nn.ELU(alpha=1.0)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.gate_norm = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(output_size, 2 * output_size),
            nn.GLU(dim=-1),
            nn.LayerNorm(output_size)
        )

    def forward(self, x):
        x = self.elu(self.fc1(x))
        x = self.fc2(x)
        x = self.gate_norm(x)
        return x

class VariableAttentionNetwork(nn.Module):
    def __init__(
        self,
        input_sizes: list,
        hidden_size: int,
        dropout: float = 0.1,
        calc_sum=True
    ):
        super().__init__()
        self.calc_sum = calc_sum
        self.hidden_size = hidden_size
        self.input_sizes = input_sizes
        self.dropout = dropout

        self.single_variable_grns = nn.ModuleList()
        self.prescalers = nn.ModuleList()
        for input_size in input_sizes:
            self.single_variable_grns.append(
                GatedResidualNetwork(
                    input_size,
                    min(input_size, hidden_size),
                    output_size=hidden_size,
                    dropout=dropout
                )
            )
            self.prescalers.append(nn.Linear(1, input_size))

        self.flattened_grn = GatedResidualNetwork(
            sum(input_sizes),
            min(hidden_size, len(input_sizes)),
            len(input_sizes),
            dropout
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor):
        var_outputs = []
        weight_inputs = []
        for i in range(len(self.input_sizes)):
            variable_embedding = x[..., i:i + 1]
            variable_embedding = self.prescalers[i](variable_embedding)
            weight_inputs.append(variable_embedding)
            var_outputs.append(self.single_variable_grns[i](variable_embedding))

        var_outputs = torch.stack(var_outputs, dim=-1)
        flat_embedding = torch.cat(weight_inputs, dim=-1)
        sparse_weights = self.flattened_grn(flat_embedding)
        sparse_weights = self.softmax(sparse_weights).unsqueeze(-2)

        outputs = var_outputs * sparse_weights
        if self.calc_sum:
            outputs = outputs.sum(dim=-1)

        return outputs, sparse_weights
    
class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False): 
        super().__init__()
        self.dims, self.contiguous = dims, contiguous
    def forward(self, x):
        if self.contiguous: return x.transpose(*self.dims).contiguous()
        else: return x.transpose(*self.dims)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x

class PatchMixerLayer(nn.Module):
    def __init__(self, dim, a=None, kernel_size=8, dropout=0.0):
        super().__init__()
        a = a or dim

        self.Resnet = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, padding='same'),
            nn.GELU(),
            nn.BatchNorm1d(dim)
        )
        self.Conv_1x1 = nn.Sequential(nn.Conv1d(dim, a, kernel_size=1),nn.GELU(),nn.BatchNorm1d(a))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.transpose(1, 2)   # [B*n_vars, patch_num, d_model] -> [B*n_vars, d_model, patch_num]
        x = x + self.Resnet(x)
        x = self.Conv_1x1(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)   # -> [B*n_vars, patch_num, a]
        return x
 
class Model(nn.Module):
    """
    PatchTST + optional PatchMixer
    """

    def __init__(self, configs, patch_len=16, stride=4):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.sparse_weights = None
        padding = stride
        
        self.n_vars = configs.enc_in  # == number of variables in x_enc last dim
        ### ---- Variable selection / gating (VAN) ----
        self.van = VariableAttentionNetwork(
            input_sizes=[1] * self.n_vars,   # one scalar per variable
            hidden_size=min(32, configs.d_model),  # can tune (e.g., 16/32/64)
            dropout=configs.dropout,
            calc_sum=True
        )
        ### patching and embedding
        self.patch_embedding = PatchEmbedding(
            configs.d_model, patch_len, stride, padding, configs.dropout)
        
        ## Patch mixer 
        self.patch_num = int((configs.seq_len - patch_len) / stride + 2)
        self.use_patch_mixer = getattr(configs, "use_patch_mixer", True)
        if self.use_patch_mixer:
            self.patch_mixer = PatchMixerLayer(
                dim=configs.d_model,
                a=getattr(configs, "patch_mixer_dim", configs.d_model),
                kernel_size=getattr(configs, "patch_mixer_kernel", 8),
                dropout=configs.dropout
            )
            
       ##### Full Attention with Physics #########
        self.attn_cls =  HybridFusedAttention(
            d_model=configs.d_model,
            n_head=configs.n_heads,
            dropout=configs.dropout,
            slice_num=16,
            fusion="gate"
        )

        def make_attn_layer():
            inner = self.attn_cls
            return AttentionLayer(
                attention=inner,
                d_model=configs.d_model,
                n_heads=configs.n_heads,
                use_qkv_projections=False,
            )

        attn_layers = [
            EncoderLayer(
                attention=make_attn_layer(),
                d_model=configs.d_model,
                d_ff=configs.d_ff,
                dropout=configs.dropout,
                activation=configs.activation,
            )
            for _ in range(configs.e_layers)
        ]
        self.encoder = Encoder(
            attn_layers=attn_layers,
            norm_layer=nn.Sequential(Transpose(1,2), nn.BatchNorm1d(configs.d_model), Transpose(1,2))
        )
       
        ### Prediction Head 
        self.head_nf = configs.d_model * self.patch_num
        self.head = FlattenHead(
            configs.enc_in,
            self.head_nf,
            configs.pred_len,
            head_dropout=configs.dropout
        )


    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, tau=None, delta=None):
        # normalize
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        
        # ---- VAN variable gating (NEW) ----
        _, sparse_weights = self.van(x_enc)              
        gate = sparse_weights.squeeze(-2)               
        # gate = sparse_weights.squeeze(-2).mean(dim=1, keepdim=True)  # [B,1,n_vars]
        x_enc = x_enc * gate                            # feature-wise gating
        self.last_van_weights = gate.detach()
        
        # [B, seq_len, nvars] -> [B, nvars, seq_len]
        x_enc = x_enc.permute(0, 2, 1)
        enc_out, n_vars = self.patch_embedding(x_enc)

        # patch mixer
        if self.use_patch_mixer:
            enc_out = self.patch_mixer(enc_out)
            # enc_out = enc_out*enc_out_pml
        # transformer encoder
        enc_out, attns = self.encoder(enc_out, attn_mask=None, tau=tau, delta=delta)

        # reshape back
        enc_out = torch.reshape(enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        enc_out = enc_out.permute(0, 1, 3, 2)  # [B, nvars, d_model, patch_num]

        # prediction head
        dec_out = self.head(enc_out)            # [B, nvars, pred_len]
        dec_out = dec_out.permute(0, 2, 1)      # [B, pred_len, nvars]

        # de-normalize
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out, attns

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None, tau=None, delta=None):
        dec_out, attns = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec, tau=tau, delta=delta)
        van_w = getattr(self, "last_van_weights", None)   # [B,T,n_vars]
        return dec_out, attns, van_w
 
def plot_attention(attnp, sequence_length, pred_length, title="Attention Plot"):
    # attnp is usually a list of layer attentions
    attn = attnp[0]   # first layer

    if isinstance(attn, np.ndarray):
        attn = torch.from_numpy(attn)

    if attn.dim() == 3:
        attn = attn[0]   

    elif attn.dim() == 4:
        attn = attn[0]   

        if attn.shape[0] <= 16:  
            attn = attn.mean(dim=0)  
        else:                      
            attn = attn.mean(dim=1)  

    else:
        raise ValueError(f"Unexpected attention shape: {attn.shape}")

    attn_np = attn.detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(3, 3), dpi=300)
    im = ax.imshow(attn_np,origin="lower",aspect="auto",vmin=0.0,vmax=attn_np.max() if attn_np.size > 0 else 1.0,cmap="inferno")

    ax.set_xlabel("Query")
    ax.set_ylabel("Key")

    tick_step = 2
    ticks_x = np.arange(0, attn_np.shape[1], tick_step)
    ticks_y = np.arange(0, attn_np.shape[0], tick_step)
    ax.set_xticks(ticks_x)
    ax.set_yticks(ticks_y)
    ax.set_xticklabels(ticks_x, fontsize=10)
    ax.set_yticklabels(ticks_y, fontsize=10)
    
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("")
    # plt.title(title)
    plt.tight_layout()
    plt.show()

def _sync_if_cuda(device):
    if isinstance(device, torch.device):
        is_cuda = (device.type == "cuda")
    else:
        is_cuda = ("cuda" in str(device))
    if is_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()

def format_seconds(sec: float) -> str:
    if sec < 1:
        return f"{sec*1000:.2f} ms"
    elif sec < 60:
        return f"{sec:.3f} s"
    else:
        m = int(sec // 60)
        s = sec - 60*m
        return f"{m:d} min {s:.1f} s"
    
def model_profile(model, config, device):

    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError as exc:
        raise ImportError(
            "fvcore is not installed. Install it using:\n"
            "pip install fvcore"
        ) from exc

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    batch_size = 1

    x_enc = torch.randn(batch_size,config.SEQ_LEN,config.ENC_IN,dtype=torch.float32,device=device)
    x_mark_enc = torch.randn(batch_size,config.SEQ_LEN,1,dtype=torch.float32,device=device)
    x_dec = torch.randn(batch_size,config.LABEL_LEN + config.PRED_LEN,config.ENC_IN,dtype=torch.float32,device=device)
    x_mark_dec = torch.randn(batch_size,config.LABEL_LEN + config.PRED_LEN,1,dtype=torch.float32,device=device)
    inputs = (x_enc,x_mark_enc,x_dec,x_mark_dec)

    # =====================================================
    #  Wrapper for tuple/list model outputs
    # =====================================================
    class ProfileWrapper(nn.Module):

        def __init__(self, wrapped_model):
            super().__init__()
            self.wrapped_model = wrapped_model

        def forward(self,x_enc,x_mark_enc,x_dec,x_mark_dec):
            output = self.wrapped_model(x_enc,x_mark_enc,x_dec,x_mark_dec)

            if isinstance(output, (tuple, list)):
                return output[0]

            if isinstance(output, dict):
                for key in ["output", "prediction", "pred", "forecast"]:
                    if key in output:
                        return output[key]

                raise ValueError(
                    "The model returned a dictionary, but no recognized "
                    "forecast key was found."
                )

            return output

    profile_model = ProfileWrapper(model).to(device)
    profile_model.eval()

    # =====================================================
    # Parameter count and model size
    # =====================================================
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )

    buffer_bytes = sum(
        buffer.numel() * buffer.element_size()
        for buffer in model.buffers()
    )

    model_size_mb = (parameter_bytes + buffer_bytes) / (1024 ** 2)

    try:
        with torch.no_grad():
            _ = profile_model(*inputs)

        if device.type == "cuda":
            torch.cuda.synchronize(device)

    except Exception as exc:
        print("\nModel profiling warm-up failed.")
        print(f"Reason: {exc}")
        return {
            "parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "model_size_mb": model_size_mb,
            "flops": None,
            "gflops": None,
            "peak_cuda_memory_mb": None,
        }

    # =====================================================
    # Peak CUDA inference memory
    # =====================================================
    peak_cuda_memory_mb = None

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        with torch.no_grad():
            _ = profile_model(*inputs)

        torch.cuda.synchronize(device)

        peak_cuda_memory_mb = (torch.cuda.max_memory_allocated(device)/ (1024 ** 2))

    # =====================================================
    #  FLOP analysis
    # =====================================================
    total_flops = None
    gflops = None
    unsupported_ops = {}

    try:
        flop_analysis = FlopCountAnalysis(
            profile_model,
            inputs
        )

        flop_analysis.tracer_warnings("none")

        flop_analysis.unsupported_ops_warnings(False)
        flop_analysis.uncalled_modules_warnings(False)

        total_flops = float(flop_analysis.total())
        gflops = total_flops / 1e9

        unsupported_ops = dict(flop_analysis.unsupported_ops())

    except Exception as exc:
        print("\nFLOP calculation failed.")
        print(f"Reason: {type(exc).__name__}: {exc}")

    print("\n===== Model Complexity =====")
    print(f"Parameters: {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")
    print(f"Model size: {model_size_mb:.3f} MB")

    if total_flops is not None:
        print(f"FLOPs per sample: {total_flops:,.0f}")
        print(f"GFLOPs per sample: {gflops:.6f}")
    else:
        print("FLOPs unavailable")

    if peak_cuda_memory_mb is not None:
        print(
            f"Peak CUDA inference memory: "
            f"{peak_cuda_memory_mb:.3f} MB"
        )
    else:
        print("Peak CUDA memory: unavailable (CPU profiling)")

    print("============================\n")

    return {
        "parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "model_size_mb": model_size_mb,
        "flops": total_flops,
        "gflops": gflops,
        "peak_cuda_memory_mb": peak_cuda_memory_mb,
        "unsupported_ops": unsupported_ops,
    }

# ====================== Training System ======================
class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = torch.device(f'cuda:{config.GPU_ID}' if config.USE_GPU else 'cpu')
        self.model.to(self.device)
        
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
        self.criterion = nn.MSELoss()
        self.best_loss = float('inf')
        self.patience_counter = 0
        
        
        self.best_state = None  
    
    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = []
        
        for batch_x, batch_y, batch_x_mark, batch_y_mark in dataloader:
            batch_x = batch_x.float().to(self.device)
            batch_y = batch_y.float().to(self.device)
            batch_x_mark = batch_x_mark.float().to(self.device)
            batch_y_mark = batch_y_mark.float().to(self.device)
            
            dec_inp = torch.zeros_like(batch_y[:, -self.config.PRED_LEN:, :]).float()
            dec_inp = torch.cat([batch_y[:, :self.config.LABEL_LEN, :], dec_inp], dim=1).float().to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            outputs, attns, van_w = outputs
            attns = [a for a in attns if a is not None]

            if len(attns) > 0:
                attns1 = torch.stack(attns, dim=0)  # [n_layers, B, L, H, S] (depending on your shapes)
                attns1 = attns1.detach().cpu().numpy()
            else:
                attns1 = None   
                         
            outputs = outputs[:, -self.config.PRED_LEN:, -1:]
  
            batch_y = batch_y[:, -self.config.PRED_LEN:, -1:].to(self.device)
            
            loss = self.criterion(outputs, batch_y)
            loss.backward()
            self.optimizer.step()
            
            total_loss.append(loss.item())
        
        return np.mean(total_loss)
    
    def validate(self, dataloader):
        self.model.eval()
        total_loss = []
        
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in dataloader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                
                dec_inp = torch.zeros_like(batch_y[:, -self.config.PRED_LEN:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.config.LABEL_LEN, :], dec_inp], dim=1).float().to(self.device)
                
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                
                outputs, attns, van_w = outputs
                
                outputs = outputs[:, -self.config.PRED_LEN:, -1:]
                batch_y = batch_y[:, -self.config.PRED_LEN:, -1:].to(self.device)
                
                loss = self.criterion(outputs, batch_y)
                total_loss.append(loss.item())
        
        return np.mean(total_loss)
    
    def train(self, train_loader, val_loader, save_path):
        print("\nStarting training...")
        train_losses = []
        val_losses = []
        _sync_if_cuda(self.device)
        t0 = time.perf_counter()

        min_delta = getattr(self.config, "MIN_DELTA", 0.0)

        for epoch in range(self.config.TRAIN_EPOCHS):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            improved = val_loss < (self.best_loss - min_delta)
            if improved:
                self.best_loss = val_loss
                self.patience_counter = 0
                self.best_state = copy.deepcopy(self.model.state_dict())

                if self.config.SAVE_CHECKPOINTS:
                    torch.save(self.best_state, save_path)
            else:
                self.patience_counter += 1

            print(
                f"Epoch {epoch + 1}/{self.config.TRAIN_EPOCHS} - "
                f"Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f} - "
                f"Patience: {self.patience_counter}/{self.config.PATIENCE}"
            )

            if (epoch + 1) % 100 == 0:
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] *= 0.5

            if self.patience_counter >= self.config.PATIENCE:
                print(
                    f"Early stopping at epoch {epoch + 1}. "
                    f"Best validation loss: {self.best_loss:.6f}"
                )
                break

        _sync_if_cuda(self.device)
        t1 = time.perf_counter()
        train_time = t1 - t0

        # Always restore the weights with the lowest validation loss.
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        elif self.config.SAVE_CHECKPOINTS and os.path.exists(save_path):
            self.model.load_state_dict(torch.load(save_path, map_location=self.device))
            
        epochs = np.arange(1, len(train_losses) + 1)
        plt.figure(figsize=(7, 3.3), dpi=300)
        plt.plot(epochs,train_losses,marker="o",markersize=4,linewidth=2,label="Training Loss")
        plt.plot(epochs,val_losses,marker="s",markersize=4,linewidth=2,label="Validation Loss")
        best_idx = int(np.argmin(val_losses))
        best_epoch = best_idx + 1
        best_val_loss = val_losses[best_idx]
        plt.scatter(best_epoch,best_val_loss,marker="*",s=130,zorder=5,label=f"Best Validation (Epoch {best_epoch})")
        plt.xlabel("Epoch", fontsize=14)
        plt.ylabel("MSE Loss", fontsize=14)
        plt.xticks(fontsize=13)
        plt.yticks(fontsize=12)
        plt.legend(fontsize=14)
        plt.tight_layout()
        if self.config.SAVE_RESULTS:
            os.makedirs(self.config.RESULTS_DIR, exist_ok=True)
            plt.savefig(os.path.join(self.config.RESULTS_DIR,f"training_validation_loss_SEQ_LEN_{self.config.SEQ_LEN}.png"),dpi=300,bbox_inches="tight")
        plt.show()
        
        print("Training completed!\n")
        print(f"Best validation loss: {self.best_loss:.6f}")
        print(f"Total training time: {format_seconds(train_time)}\n")
        return train_time
    
    def predict(self, dataloader, dataset, save_stride=None):
        self.model.eval()
        preds = []
        trues = []
        attn1 = []
        van1 = []
        if save_stride is None:
            save_stride = self.config.PRED_LEN
        # ---- timing ----
        n_batches_used = 0
        _sync_if_cuda(self.device)
        t0 = time.perf_counter()
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(dataloader):
                # only save every `save_stride` samples to avoid dense overlap
                if i % save_stride != 0:
                    continue

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.config.PRED_LEN:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.config.LABEL_LEN, :], dec_inp], dim=1).float().to(self.device)

                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                
                outputs, attns, van_w = outputs
             
                
                if i == 0:  # Visualize for the first sample in the batch for simplicity
                    plot_attention(attns, self.config.SEQ_LEN, self.config.PRED_LEN)
                     
                outputs = outputs[:, -self.config.PRED_LEN:, -1:]
                batch_y = batch_y[:, -self.config.PRED_LEN:, -1:].to(self.device)

                pred = outputs.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()

                if self.config.INVERSE:
                    pred = dataset.inverse_transform(pred.reshape(-1, 1)).reshape(pred.shape)
                    true = dataset.inverse_transform(true.reshape(-1, 1)).reshape(true.shape)

                preds.append(pred)
                trues.append(true)
                attn1.append(attns)
                van1.append(van_w)
                n_batches_used += 1
                
        _sync_if_cuda(self.device)
        t1 = time.perf_counter()
        infer_time = t1 - t0   
        
        preds = np.concatenate(preds, axis=0) if len(preds) > 0 else np.empty((0,))
        trues = np.concatenate(trues, axis=0) if len(trues) > 0 else np.empty((0,))
        
        # Each batch produces PRED_LEN outputs (but you are skipping by save_stride)
        n_forecasts = n_batches_used * self.config.PRED_LEN
        time_per_forecast = infer_time / max(1, n_forecasts)
        time_per_batch = infer_time / max(1, n_batches_used)
    
        timing = {
            "infer_time_sec": infer_time,
            "n_batches_used": n_batches_used,
            "n_forecasts": n_forecasts,
            "time_per_batch_sec": time_per_batch,
            "time_per_forecast_sec": time_per_forecast,
        }        
        
        return preds, trues, attn1, timing

    def predict_with_interval(self, dataloader, dataset, aci=None, save_stride=None):
        """
        Sequential prediction with optional Adaptive Conformal Inference (ACI).
        Returns:
            preds, trues, lowers, uppers, q_values
        """
        self.model.eval()
        preds, trues = [], []
        lowers, uppers, q_values = [], [], []
    
        if save_stride is None:
            save_stride = self.config.PRED_LEN
            
        # ---- timing ----
        n_batches_used = 0
        _sync_if_cuda(self.device)
        t0 = time.perf_counter()
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(dataloader):
                if i % save_stride != 0:
                    continue
    
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
    
                dec_inp = torch.zeros_like(batch_y[:, -self.config.PRED_LEN:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.config.LABEL_LEN, :], dec_inp], dim=1).float().to(self.device)
    
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                outputs, attns, van_w = outputs

    
                outputs = outputs[:, -self.config.PRED_LEN:, -1:]
                batch_y = batch_y[:, -self.config.PRED_LEN:, -1:]
    
                pred = outputs.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()
    
                if self.config.INVERSE:
                    pred = dataset.inverse_transform(pred.reshape(-1, 1)).reshape(pred.shape)
                    true = dataset.inverse_transform(true.reshape(-1, 1)).reshape(true.shape)
    
                preds.append(pred)
                trues.append(true)
                n_batches_used += 1
                
                if aci is not None:
                    # for PRED_LEN > 1, treat the whole horizon jointly using max-abs score
                    y_hat = pred.reshape(-1)
                    y_true = true.reshape(-1)
    
                    lower, upper, q = aci.predict_interval(y_hat)
                    aci.update(y_true, y_hat)
    
                    lowers.append(np.asarray(lower).reshape(pred.shape))
                    uppers.append(np.asarray(upper).reshape(pred.shape))
                    q_values.append(q)

        _sync_if_cuda(self.device)
        t1 = time.perf_counter()
        infer_time = t1 - t0 
        
        preds = np.concatenate(preds, axis=0) if len(preds) > 0 else np.empty((0,))
        trues = np.concatenate(trues, axis=0) if len(trues) > 0 else np.empty((0,))
    
        if aci is not None and len(lowers) > 0:
            lowers = np.concatenate(lowers, axis=0)
            uppers = np.concatenate(uppers, axis=0)
            q_values = np.asarray(q_values)
        else:
            lowers, uppers, q_values = None, None, None
            
        # Each batch produces PRED_LEN outputs (but you are skipping by save_stride)
        n_forecasts = n_batches_used * self.config.PRED_LEN
        time_per_forecast = infer_time / max(1, n_forecasts)
        time_per_batch = infer_time / max(1, n_batches_used)
    
        timing = {
            "infer_time_sec": infer_time,
            "n_batches_used": n_batches_used,
            "n_forecasts": n_forecasts,
            "time_per_batch_sec": time_per_batch,
            "time_per_forecast_sec": time_per_forecast}           
        
        return preds, trues, lowers, uppers, q_values, timing
    
### ====================== Utility Functions ======================
def compute_metrics(predictions, ground_truth):
    mae = np.mean(np.abs(predictions - ground_truth))
    nmae = mae/(ground_truth.max()-ground_truth.min())
    rmse = np.sqrt(np.mean((predictions - ground_truth) ** 2))
    nrmse = rmse/(ground_truth.max()-ground_truth.min())
    _eps = 1e-6
    mape = np.mean(np.abs((predictions - ground_truth) / (ground_truth + _eps))) ## * 100
    smape = float(np.mean(2 * np.abs(predictions - ground_truth) / (np.abs(ground_truth) + np.abs(predictions)))) ##  * 100
    r2 = r2_score(ground_truth.flatten(), predictions.flatten())
    denom = np.mean(ground_truth)
    denom1 = np.max(ground_truth) - np.min(ground_truth)
    rrmse = 100.0 * rmse / denom
    rmae = 100.0 * mae / denom

    return {
        'RMSE': rmse,
        'nRMSE': nrmse,
        'rRMSE': rrmse,
        'MAE': mae,
        'nMAE': nmae,
        'rMAE': rmae,
        'MAPE': mape,
        'sMAPE': smape,
        'R2': r2,
    }

def compute_interval_metrics(y_true, lower, upper, alpha=0.1):
    y_true = np.asarray(y_true).reshape(-1)
    lower = np.asarray(lower).reshape(-1)
    upper = np.asarray(upper).reshape(-1)

    covered = ((y_true >= lower) & (y_true <= upper)).astype(float)
    picp = covered.mean()                         # Prediction Interval Coverage Probability
    mpiw = np.mean(upper - lower)                # Mean Prediction Interval Width
    pinaw = mpiw/(np.max(y_true) - np.min(y_true))
    target_coverage = 1.0 - alpha
    coverage_gap = abs(picp - target_coverage)

    return {
        "PICP": picp,
        "MPIW": mpiw,
        "PINAW": pinaw,
        "Target_Coverage": target_coverage,
        "CoverageGap": coverage_gap,
    }

def compute_interval_metrics_aci(y_true, y_pred, lower, upper, alpha=0.1):
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    lower = lower.reshape(-1)
    upper = upper.reshape(-1)

    covered = ((y_true >= lower) & (y_true <= upper)).astype(float)
    coverage = float(np.mean(covered))
    avg_width = float(np.mean(upper - lower))
    pinaw = avg_width/(np.max(y_true) - np.min(y_true))

    target_coverage = 1.0 - alpha
    coverage_gap = abs(coverage - target_coverage)

    return {
        "Coverage": coverage,
        "TargetCoverage": target_coverage,
        "CoverageGap": coverage_gap,
        "AvgWidth": avg_width,
        "PINAW": pinaw
    }

def show_prediction_intervals(predictions, ground_truth, lower, upper, warmup=0, max_points=None):
    pred = np.asarray(predictions).reshape(-1)
    true = np.asarray(ground_truth).reshape(-1)
    lower = np.asarray(lower).reshape(-1)
    upper = np.asarray(upper).reshape(-1)

    # keep all arrays aligned
    n = min(len(pred), len(true), len(lower), len(upper))
    pred = pred[:n]
    true = true[:n]
    lower = lower[:n]
    upper = upper[:n]

    start = max(0, warmup)
    # end = n if max_points is None else min(n, start + max_points)
    end = len(true)
    x = np.arange(start, end)
    pred_s = pred[start:end]
    true_s = true[start:end]
    lower_s = lower[start:end]
    upper_s = upper[start:end]

    # points outside interval
    outside = (true_s < lower_s) | (true_s > upper_s)

    fig, ax = plt.subplots(figsize=(7.3, 3.3), dpi=300)

    # main plot
    band = ax.fill_between(x, lower_s, upper_s,color="#e99696", alpha=0.45, label="CPTC")
    true_line, = ax.plot(x, true_s, color="black", lw=1.5, label="True value")
    pred_line, = ax.plot(x, pred_s, color="#d55a4a", lw=1.5, ls="--", label="Predicted value")
    out_pts = ax.scatter(x[outside], true_s[outside],
                        marker="x", s=30, linewidths=0.9, label="Outside interval", color="blue")

    ax.set_xlabel("Time step (unit = hour)", fontsize=12)
    ax.set_ylabel("Dataset-A (MW)", fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.xlim(1, 723)

    # ax.tick_params(labelsize=10)
    # ax.grid(True, alpha=0.25)

    # # match overall bounds more closely
    # ax.set_xlim(x[0], end+1)
    # ax.set_ylim(0.0, max(1.05, upper_s.max() * 1.02))

    # legend order to match image
    handles = [true_line, pred_line, band, out_pts]
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=4,frameon=False, fontsize=11)
    
    ## plt.tight_layout(rect=[0, 0, 1, 0.92])
    ## zoom region on main axes
    x1, x2 = 650, 720
    y1, y2 = 610, 675
    rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="black", linewidth=1.0, ls="--")
    ax.add_patch(rect)

    # inset
    # axins = inset_axes(ax, width="32%", height="32%", loc="lower left",
    #                     bbox_to_anchor=(0.17, 0.01, 1.1, 1),
    #                     bbox_transform=ax.transAxes, borderpad=0)

    axins1 = inset_axes(ax, width="32%", height="32%", loc="lower left",
                        bbox_to_anchor=(0.64, 0.01, 1.1, 1),
                        bbox_transform=ax.transAxes, borderpad=0)

    axins1.fill_between(x, lower_s, upper_s, color="#e99696", alpha=0.45)
    axins1.plot(x, true_s, color="black", lw=2.0)
    axins1.plot(x, pred_s, color="#d55a4a", lw=2.0, ls="--")
    axins1.scatter(x[outside], true_s[outside], marker="x", s=50, linewidths=0.9, color="blue",)
    axins1.set_xlim(x1, x2)
    axins1.set_ylim(y1, y2)
    axins1.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    # axins.grid(True, alpha=0.2)

    # connector lines
    arrow1 = ConnectionPatch(
    xyA=(0.8, 1), coordsA=axins1.transAxes,   # center of inset
    xyB=(690, 610), coordsB=ax.transData,        # corner of zoom box
    arrowstyle="<-",
    linestyle="-",
    color="black",
    lw=1.0)

    
    # zoom region on main axes
    x1, x2 = 70, 155   ## 155, 215
    y1, y2 = 470, 570   ##590, 650
    rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                      fill=False, edgecolor="black", linewidth=1.0, ls="--")
    ax.add_patch(rect)

    # inset
    axins = inset_axes(ax, width="32%", height="32%", loc="lower left",
                        bbox_to_anchor=(0.2, 0.01, 1, 1),
                        bbox_transform=ax.transAxes, borderpad=0)

    axins.fill_between(x, lower_s, upper_s, color="#e99696", alpha=0.45)
    axins.plot(x, true_s, color="black", lw=2.0)
    axins.plot(x, pred_s, color="#d55a4a", lw=2.0, ls="--")
    axins.scatter(x[outside], true_s[outside], marker="x", s=50, linewidths=0.9, color="blue",)

    axins.set_xlim(x1, x2)
    axins.set_ylim(y1, y2)
    axins.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    # axins.grid(True, alpha=0.2)

    # ### connector lines
    arrow = ConnectionPatch(
    xyA=(0.3, 1), coordsA=axins.transAxes,   # center of inset
    xyB=(155, 510), coordsB=ax.transData,        # corner of zoom box
    arrowstyle="<-",
    linestyle="-",
    color="black",
    lw=1.0)

    fig.add_artist(arrow)
    fig.add_artist(arrow1)
    plt.tight_layout()
    plt.show()

def show_prediction_intervals_aci(predictions, ground_truth, lower, upper, warmup=0, max_points=None):
    pred = np.asarray(predictions).reshape(-1)
    true = np.asarray(ground_truth).reshape(-1)
    lower = np.asarray(lower).reshape(-1)
    upper = np.asarray(upper).reshape(-1)

    # keep all arrays aligned
    n = min(len(pred), len(true), len(lower), len(upper))
    pred = pred[:n]
    true = true[:n]
    lower = lower[:n]
    upper = upper[:n]

    start = max(0, warmup)
    # end = n if max_points is None else min(n, start + max_points)
    end = len(true)
    x = np.arange(start, end)
    pred_s = pred[start:end]
    true_s = true[start:end]
    lower_s = lower[start:end]
    upper_s = upper[start:end]

    # points outside interval
    outside = (true_s < lower_s) | (true_s > upper_s)

    fig, ax = plt.subplots(figsize=(7.3, 3.3), dpi=300)

    # main plot
    band = ax.fill_between(x, lower_s, upper_s,color="#e99696", alpha=0.45, label="ACI")
    true_line, = ax.plot(x, true_s, color="black", lw=1.5, label="True value")
    pred_line, = ax.plot(x, pred_s, color="#d55a4a", lw=1.5, ls="--", label="Predicted value")
    out_pts = ax.scatter(x[outside], true_s[outside],
                         marker="x", s=30, linewidths=0.9, label="Outside interval", color="blue",)

    ax.set_xlabel("Time step (unit = hour)", fontsize=12)
    ax.set_ylabel("Data-A (mw)", fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.xlim(1, 723)

    # ax.tick_params(labelsize=10)
    # ax.grid(True, alpha=0.25)

    # # match overall bounds more closely
    # ax.set_xlim(x[0], end+1)
    # ax.set_ylim(0.0, max(1.05, upper_s.max() * 1.02))

    # legend order to match image
    handles = [true_line, pred_line, band, out_pts]
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=4,frameon=False, fontsize=11)
    
    ## plt.tight_layout(rect=[0, 0, 1, 0.92])
    ## zoom region on main axes
    x1, x2 = 650, 720
    y1, y2 = 610, 675
    rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="black", linewidth=1.0, ls="--")
    ax.add_patch(rect)

    # inset
    # axins = inset_axes(ax, width="32%", height="32%", loc="lower left",
    #                     bbox_to_anchor=(0.17, 0.01, 1.1, 1),
    #                     bbox_transform=ax.transAxes, borderpad=0)

    axins1 = inset_axes(ax, width="32%", height="32%", loc="lower left",
                        bbox_to_anchor=(0.64, 0.01, 1.1, 1),
                        bbox_transform=ax.transAxes, borderpad=0)

    axins1.fill_between(x, lower_s, upper_s, color="#e99696", alpha=0.45)
    axins1.plot(x, true_s, color="black", lw=2.0)
    axins1.plot(x, pred_s, color="#d55a4a", lw=2.0, ls="--")
    axins1.scatter(x[outside], true_s[outside], marker="x", s=50, linewidths=0.9, color="blue",)
    axins1.set_xlim(x1, x2)
    axins1.set_ylim(y1, y2)
    axins1.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    # axins.grid(True, alpha=0.2)

    # connector lines
    arrow1 = ConnectionPatch(
    xyA=(0.8, 1), coordsA=axins1.transAxes,   # center of inset
    xyB=(690, 610), coordsB=ax.transData,        # corner of zoom box
    arrowstyle="<-",
    linestyle="-",
    color="black",
    lw=1.0)

    
    # zoom region on main axes
    x1, x2 = 70, 155   ## 155, 215
    y1, y2 = 470, 570   ##590, 650
    rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                      fill=False, edgecolor="black", linewidth=1.0, ls="--")
    ax.add_patch(rect)

    # inset
    axins = inset_axes(ax, width="32%", height="32%", loc="lower left",
                        bbox_to_anchor=(0.2, 0.01, 1, 1),
                        bbox_transform=ax.transAxes, borderpad=0)

    axins.fill_between(x, lower_s, upper_s, color="#e99696", alpha=0.45)
    axins.plot(x, true_s, color="black", lw=2.0)
    axins.plot(x, pred_s, color="#d55a4a", lw=2.0, ls="--")
    axins.scatter(x[outside], true_s[outside], marker="x", s=50, linewidths=0.9, color="blue",)

    axins.set_xlim(x1, x2)
    axins.set_ylim(y1, y2)
    axins.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    # axins.grid(True, alpha=0.2)

    # ### connector lines
    arrow = ConnectionPatch(
    xyA=(0.3, 1), coordsA=axins.transAxes,   # center of inset
    xyB=(155, 510), coordsB=ax.transData,        # corner of zoom box
    arrowstyle="<-",
    linestyle="-",
    color="black",
    lw=1.0)

    fig.add_artist(arrow)
    fig.add_artist(arrow1)
    plt.tight_layout()
    plt.show()
    
def save_metrics_only(metrics: dict, save_dir: str, tag: str = ""):
    """
    Save metrics to <save_dir>/metrics.txt (and optionally tag the run).
    Creates the directory if needed. Does not save plots or CSVs.
    """
    os.makedirs(save_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    path = os.path.join(save_dir, "metrics.txt")
    with open(path, "a", encoding="utf-8") as f:
        if tag:
            f.write(f"[{tag}] ")
        f.write(f"{stamp}\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v:.6f}\n")
        f.write("-" * 32 + "\n")
    print(f"  Metrics saved to: {path}")

# ---- Adapter to hydrate lower_case fields expected elsewhere ----
def hydrate_args(cfg: Config):
    # Map to lower-case
    cfg.task_name = 'short_term_forecast'
    cfg.seq_len = cfg.SEQ_LEN
    cfg.label_len = cfg.LABEL_LEN
    cfg.pred_len = cfg.PRED_LEN
    cfg.d_model = cfg.D_MODEL
    cfg.n_heads = cfg.N_HEADS
    cfg.e_layers = cfg.E_LAYERS
    cfg.d_ff = cfg.D_FF
    cfg.dropout = cfg.DROPOUT
    cfg.activation = cfg.ACTIVATION
    cfg.use_norm = cfg.USE_NORM
    cfg.learning_rate = cfg.LEARNING_RATE
    cfg.batch_size = cfg.BATCH_SIZE
    cfg.train_epochs = cfg.TRAIN_EPOCHS
    cfg.patience = cfg.PATIENCE
    cfg.use_gpu = cfg.USE_GPU
    cfg.checkpoints = cfg.CHECKPOINT_DIR
    cfg.results_dir = cfg.RESULTS_DIR
    cfg.inverse = cfg.INVERSE
    cfg.embed = 'fixed'
    cfg.freq = 'h'
    cfg.output_attention = False
    cfg.class_strategy = 'projection'
    cfg.factor = 5
    cfg.use_amp = False
    cfg.use_multi_gpu = False
    cfg.device_ids = [cfg.GPU_ID]
    cfg.data = cfg.DATASET
    cfg.features = 'M'
    cfg.enc_in = cfg.ENC_IN
    cfg.mix = True
    cfg.padding = 0
    cfg.patch_len = 16
    cfg.stride = 4
    
    ###  PatchMixer settings
    cfg.use_patch_mixer = True
    cfg.patch_mixer_dim = cfg.D_MODEL    
    cfg.patch_mixer_kernel = 4
    
    return cfg

# ====================== Main Execution ======================
def main(pred_len, seq_len):
    """
    Run one experiment for a given (pred_len, seq_len).
    """
    # recompute test_ratio for this horizon
    global test_ratio
    test_ratio = (len(full_data) - (training_set_split - (pred_len - 1))) / len(full_data)

    # --- build config ---
    config = Config()
    config.PRED_LEN = pred_len          # override class defaults
    config.SEQ_LEN  = seq_len
    config.DataA_PRED_START = training_set_split - pred_len + 1
    config.DataB_PRED_START = training_set_split - pred_len + 1

    config = hydrate_args(config)
    
    # Backward-compatible defaults if flags are missing
    if not hasattr(config, 'SAVE_CHECKPOINTS'):
        config.SAVE_CHECKPOINTS = False
    if not hasattr(config, 'SAVE_RESULTS'):
        config.SAVE_RESULTS = False
    
    if config.USE_GPU:
        torch.cuda.set_device(config.GPU_ID)
    
    print("="*60)
    print(f"Prediction Horizon: {config.PRED_LEN} steps")
    print("="*60)
    
    config.LOAD_MODEL = False
        
    
    # Dataset selection
    if config.DATASET == 'DataA':
        data_path = config.DataA_PATH
        pred_start = config.DataA_PRED_START
    else:
        data_path = config.DataB_PATH
        pred_start = config.DataB_PRED_START
    
    print(f"Dataset: {config.DATASET}")

    
    # Model checkpoint with prediction length
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f'{config.DATASET}_pred{config.PRED_LEN}_model.pth')

    if config.LOAD_MODEL:
        if config.SAVE_CHECKPOINTS and not os.path.exists(checkpoint_path):
            print(f"\n[ERROR] Model not found: {checkpoint_path}")
            print(f"Please train model for {config.PRED_LEN}-step prediction first.")
            return

    # Prepare datasets
    print("\nPreparing datasets...")
    test_dataset = FCDataset(data_path, mode='test', seq_len=config.SEQ_LEN,
                            pred_len=config.PRED_LEN, target=config.TARGET,
                            pred_start_point=pred_start, label_len=config.LABEL_LEN, config=config)
    test_dataset.plot_decomposition(index=-1)
    
    test_loader = DataLoader(test_dataset, batch_size=1, 
                           shuffle=False, num_workers=config.NUM_WORKERS, drop_last=False)

    
    if not config.LOAD_MODEL:
        train_dataset = FCDataset(data_path, mode='train', seq_len=config.SEQ_LEN,
                                  pred_len=config.PRED_LEN, target=config.TARGET,
                                  pred_start_point=pred_start, label_len=config.LABEL_LEN,
                                  val_ratio=0.10, config=config)
        train_dataset.plot_decomposition(index=-1)

        val_dataset = FCDataset(data_path, mode='val', seq_len=config.SEQ_LEN,
                                pred_len=config.PRED_LEN, target=config.TARGET,
                                pred_start_point=pred_start, label_len=config.LABEL_LEN,
                                val_ratio=0.10, config=config)

        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE,
                                  shuffle=True, num_workers=config.NUM_WORKERS, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE,
                                shuffle=False, num_workers=config.NUM_WORKERS, drop_last=False)

        print(f"Train: {len(train_dataset)}, Validation: {len(val_dataset)}")
        print(f"Test: {len(test_dataset)}")
    
    print("\nTraining audit...")
    audit_causal_iceemdan(train_dataset)
    
    print("\nTest audit...")
    audit_causal_iceemdan(test_dataset)

    ### Infer the actual feature width after replacing global IMF columns with ###
    reference_dataset = train_dataset if not config.LOAD_MODEL else test_dataset
    actual_input_size = len(reference_dataset.feature_names)
    config.ENC_IN = config.DEC_IN = config.C_IN = config.C_OUT = actual_input_size
    config.enc_in = config.dec_in = config.c_in = config.c_out = actual_input_size
    print(f"Causal model inputs ({actual_input_size}): {reference_dataset.feature_names}")

    # Initialize model and trainer
    model = Model(config, patch_len=config.patch_len,  stride=config.stride)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    ### Model complexity ####
    device = torch.device(f'cuda:{config.GPU_ID}' if config.USE_GPU else 'cpu')
    model_profile(model, config, device)

    trainer = Trainer(model, config)
    train_time = None
    ## Train or load model
    if config.LOAD_MODEL:
        if config.SAVE_CHECKPOINTS:
            print(f"Loading model: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=trainer.device)
            model.load_state_dict(checkpoint)
            model.to(trainer.device)
            print("Model loaded successfully!")
        else:
            print("LOAD_MODEL=True but SAVE_CHECKPOINTS=False: nothing to load; set LOAD_MODEL=False to train.")
            return
    else:
        trainer.train(train_loader, val_loader, checkpoint_path)
        if config.SAVE_CHECKPOINTS:
            print(f"Model saved: {checkpoint_path}")
            
    print("\nPredicting...")
    if config.USE_ACI:
        aci = AdaptiveConformalInterval(
            alpha=config.PI_ALPHA,
            gamma=config.ACI_GAMMA,
            warmup=config.ACI_WARMUP,
            update_method=config.ACI_UPDATE_METHOD,
            momentum_bw=config.ACI_MOMENTUM_BW
        )
    
        pred_preds, pred_trues, pred_lowers, pred_uppers, q_values, pred_timing = trainer.predict_with_interval(
            test_loader, test_dataset, aci=aci)
    
        pred_metrics = compute_metrics(pred_preds, pred_trues)
        pi_metrics = compute_interval_metrics_aci(
            pred_trues, pred_preds, pred_lowers, pred_uppers, alpha=config.PI_ALPHA
        )
    
        print("Point Prediction Results:")
        for key, value in pred_metrics.items():
            print(f"  {key}: {value:.4f}")
    
        print("\nPrediction Interval Results:")
        for key, value in pi_metrics.items():
            print(f"  {key}: {value:.6f}")
    
        print("\n(Showing ACI interval visualization)")
        show_prediction_intervals_aci(pred_preds, pred_trues, pred_lowers, pred_uppers)
    
    else:
        # ================= Conformal Prediction Intervals =================
        alpha = 0.1   # 90% interval
        gamma = 0.02  # smaller update step is usually more stable
        pred_preds, pred_trues, attnp, pred_timing = trainer.predict(test_loader, test_dataset)
        pred_metrics = compute_metrics(pred_preds, pred_trues)
        cptc_out = build_cptc_intervals_from_point_forecasts(
            y_true=pred_trues,
            y_pred=pred_preds,
            alpha=alpha,
            gamma=gamma,
            warmup= -pred_trues.shape[0],  ## max(25, int(0.2 * len(pred_trues))),
            min_residuals=25
        )
        
        lower_pi = cptc_out["lower"]
        upper_pi = cptc_out["upper"]
        warmup = cptc_out["warmup"]
        
        interval_metrics = compute_interval_metrics(
            y_true=pred_trues[warmup:],
            lower=lower_pi[warmup:],
            upper=upper_pi[warmup:],
            alpha=alpha
        )
        print("Prediction Results:")
        for key, value in pred_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        print("\nPrediction Interval Results for CPTC:")
        for key, value in interval_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        print("\n(Showing prediction intervals)")
        show_prediction_intervals(pred_preds, pred_trues, lower_pi, upper_pi, warmup=warmup) 

    
    print("\n===== Computational Time =====")
    if train_time is not None:
        print(f"Training time (total): {format_seconds(train_time)}")
    
    print(f"Inference time (total): {format_seconds(pred_timing['infer_time_sec'])}")
    print(f"Batches used (after stride): {pred_timing['n_batches_used']}")
    print(f"Forecast points produced: {pred_timing['n_forecasts']}")
    print(f"Avg time / batch: {format_seconds(pred_timing['time_per_batch_sec'])}")
    print(f"Avg time / forecast step: {format_seconds(pred_timing['time_per_forecast_sec'])}")
    print("==============================\n")
    
    print("\n===== Saved data =====")
    # out_name = f"IPatchTST-Dataset-A{config.SEQ_LEN}.csv"
    # df = pd.DataFrame({
    #     "True_Value": pred_trues.reshape(-1),
    #     "Predicted_Value": pred_preds.reshape(-1),
    #     ## 'LU':  lower_pi, 
    #     ## 'UB': upper_pi,
    #     "Error": pred_trues.reshape(-1) - pred_preds.reshape(-1)
    # })
    # df.to_csv(out_name, index=False)
    # print("Saved:", out_name)
    

#### Feature Interpretability ####
    feature_names = reference_dataset.feature_names

    history_weights_mean = (model.last_van_weights.cpu().mean(dim=(0,1)).numpy())
    importance = history_weights_mean
    print(sorted(importance))

    plt.figure(figsize=(7, 4), dpi=300)
    plt.bar(feature_names,importance)
    plt.ylabel("Importance Weight", fontsize= 18)
    plt.xlabel("Features", fontsize= 20)
    plt.title("Variable Selection Network Feature Importance")
    plt.xticks(rotation=90, ha='center')
    plt.grid(alpha=0.1)
    plt.tight_layout()
    plt.xticks(fontsize= 16)
    plt.yticks(fontsize= 16)
    plt.show()
    
    weights = model.last_van_weights[0].detach().cpu().numpy()

    # Ensure feature names match the model input order.
    assert weights.shape[1] == len(feature_names), (
        f"weights has {weights.shape[1]} variables, "
        f"but feature_names has {len(feature_names)} names."
    )
    
    plt.figure(figsize=(7,4), dpi=300)
    heatmap = plt.imshow(weights.T,  aspect="auto", origin="lower",interpolation="nearest")
    # Feature names on the vertical axis
    plt.yticks(ticks=np.arange(len(feature_names)),labels=feature_names,fontsize=16)
    plt.xticks(fontsize=15)
    plt.xlabel("Time index in input window", fontsize=17)
    cbar = plt.colorbar(heatmap)
    cbar.set_label("VAN weight", fontsize=18)
    cbar.ax.tick_params(labelsize=14)
    
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    #### all combinations of PRED_LEN and SEQ_LEN
    pred_lens = [1]
    seq_lens  = [12, 24, 36, 48, 96] 

    for pl in pred_lens:
        for sl in seq_lens:
            print("\n\n" + "*" * 60)
            print(f"Running experiment: PRED_LEN = {pl}, SEQ_LEN = {sl}")
            print("*" * 60)
            main(pl, sl)