# Code Explanations

## 1. `Foraging/Frequency-range-50/code.py`

This script implements an EEG classification pipeline using Frequency Domain features. It focuses on the 0-50 Hz frequency range.

**Key Features:**
*   **Data Loading:** Reads CSV files from `separated_classes` containing EEG data for 'stay' and 'leave' classes.
*   **Preprocessing:** Pads or truncates data to a fixed length.
*   **Feature Extraction:** Computes FFT (Fast Fourier Transform) and extracts frequency components up to 50 Hz.
*   **Data Balancing:** Uses `RandomOverSampler` to handle class imbalance in the training set.
*   **Models:** Implements three deep learning models:
    *   `EEGNet`: A Convolutional Neural Network tailored for EEG.
    *   `LMDA`: A custom model (likely Lightweight Multi-scale Depth-wise Attention) utilizing depth-wise attention.
    *   `GCN` (Graph Convolutional Network): Constructs graphs based on channel correlations (>0.7) and processes them.
*   **Training & Evaluation:** Trains each model for 20 epochs and evaluates using Confusion Matrix and ROC AUC.

## 2. `Foraging/Frequency-range-100/code.py`

This script is nearly identical to `Foraging/Frequency-range-50/code.py`, but it targets the 0-100 Hz frequency range.

**Key Differences:**
*   `max_freq = 100` instead of 50.
*   The number of frequency bins (`freq_bins`) is calculated to cover up to 100 Hz.

## 3. `Foraging/ICLR/code.py`

This script appears to be a version prepared for a conference submission (ICLR) or following a specific methodology. It focuses on using a Graph Convolutional Network (GCN).

**Key Features:**
*   **Sampling Rate:** Sets `sampling_rate = 500`.
*   **Feature Extraction:** Uses FFT features up to 50 Hz.
*   **Graph Construction:** Builds a graph where nodes are EEG channels. Edges are created if the Pearson correlation between channels exceeds 0.7. Edge weights are the absolute correlation values.
*   **Model:** `GCNNet`, a 2-layer GCN with global mean pooling.
*   **Evaluation:** Uses Stratified K-Fold Cross-Validation (5 folds). Reports AUROC and Weighted F1-score with standard deviations. Displays averaged Confusion Matrix and ROC curves.

## 4. `Foraging/LMDANet_Proper Epochs_BCE/code.py`

This script focuses on training an `EEGNet` model using Binary Cross Entropy (BCE) loss on raw time-series data (not frequency domain).

**Key Features:**
*   **Data Split:** Splits the data into 10 equal parts (`X_splits`, `y_splits`) and saves them to an `equal_splits` folder.
*   **Model:** Uses `EEGNet` adapted for time-series input (`n_times` dimension). It uses `BCEWithLogitsLoss`.
*   **Class Weights:** Calculates positive class weights to handle imbalance within the loss function.
*   **Training:** Performs a 10-fold cross-validation-like procedure (iterating through splits as test sets).
*   **Metrics:** Accuracy, Confusion Matrix, and ROC Curve per fold.

## 5. `Foraging/epochs/code.py`

This script is for **preprocessing and epoch extraction** using the MNE-Python library. It does not train models but prepares the data.

**Key Features:**
*   **Input:** Reads raw EEG data from `.set` files (EEGLAB format) and channel locations from a `.ced` file.
*   **Channel Mapping:** Renames non-standard channels (e.g., 'F9' to 'IO') to match the layout.
*   **Montage:** Applies the standard digitizer montage.
*   **Event Processing:** Looks for 'c' (Click/Forage) and 'N' (Next/Leave) events.
    *   Defines 'Leave' epochs if a 'c' is immediately followed by 'N'.
    *   Defines 'Stay' epochs otherwise.
*   **Epoching:** Extracts time windows (-1s to 0s) relative to the event.
*   **Visualization:** Generates and saves topomaps for average activity.
*   **Output:** Saves the processed epochs as `.fif` files.

## 6. `Foraging/LMDANet_K-Fold_Oversampling/code.py`

This script trains a Lightweight Multi-scale Depth-wise Attention Network (LMDA-Net) using K-Fold cross-validation and oversampling.

**Key Features:**
*   **Input:** Reads pre-processed `.fif` epochs files (Stay/Leave) from `processed_results`.
*   **Oversampling:** Balances the dataset by randomly duplicating samples from the minority class.
*   **Model:** `LMDA` (Simplified version). It uses a 2D convolution followed by Gelu activation and Average Pooling.
*   **Training:** 5-Fold Stratified Cross-Validation.
*   **Metrics:** Accuracy, Loss curves (Train vs Val), Confusion Matrix, and ROC AUC per fold.
*   **Re-evaluation:** It seems to re-instantiate and re-train the model to generate the final plots, which is a bit redundant but functional for generating per-fold reports.

## 7. `Foraging/EEGGNN_Oversampling/code.py`

This script uses a Graph Neural Network (GNN) with GIN (Graph Isomorphism Network) convolution layers.

**Key Features:**
*   **Data Loading:** Loads `X_split_bal_*.npy` files, which suggests it expects pre-split and balanced data.
*   **Graph Construction:** Creates graphs where nodes are channels. Edges are formed based on Pearson correlation (>0.6).
*   **Oversampling (Graph Level):** Implements a custom `oversample_minority` function that works on list of PyG `Data` objects.
*   **Model:** `EEGGNN` using `GINConv`.
*   **Training:** 10-Fold Cross-Validation. Uses mixed precision training (`autocast`, `GradScaler`).
*   **Evaluation:** Aggregates predictions across all folds to produce a global Confusion Matrix and ROC Curve.

## 8. `Foraging/Changed-sampling-rate-500./code.py`

This script explicitly corrects the sampling rate to 500 Hz (likely addressing an issue in other scripts where it might have been default or wrong).

**Key Features:**
*   **Sampling Rate:** Hardcoded `sampling_rate = 500`.
*   **Frequency Features:** Calculates FFT bins up to 50 Hz based on the 500 Hz sampling rate.
*   **Models:**
    *   `EEGNet`: Implements the standard EEGNet architecture with Depthwise and Separable convolutions.
    *   `GCN`: Standard Graph Convolutional Network.
*   **Feature Visualization:** Includes code to visualize the intermediate feature maps (Temporal, Spatial, Final features for EEGNet; Layer 1/2 for GCN).
*   **Metrics:** Tracks Accuracy, AUC, and F1-score across 5 folds. Plots these metrics and training loss.

## 9. `Foraging/EEGGNN_ENV_Correlation_Coherence_PLV_Oversampling/code.py`

This is a comprehensive script that compares different functional connectivity measures for graph construction.

**Key Features:**
*   **Connectivity Measures:** Computes and compares:
    *   **Pearson Correlation (CORR)**
    *   **Coherence (COH)** using `scipy.signal.coherence`
    *   **Phase Locking Value (PLV)** using Hilbert transform.
*   **Data Handling:** Loads specific environment data (`env1`, `env2`) from CSV files.
*   **Saving:** Saves the computed connectivity matrices for later use.
*   **Model:** `EEGGNNWithFeatures` (GIN-based) that returns both logits and intermediate features.
*   **Training:** Trains separate models for each environment and connectivity type combination.
*   **Visualizations:** detailed layer-wise feature visualizations during evaluation.

## 10. `Foraging/Frequency-range-150/code.py`

Similar to the other frequency range scripts, this one targets the 0-150 Hz range.

**Key Differences:**
*   `max_freq = 150` Hz.
*   Calculates bins to cover up to 150 Hz.
*   Uses the same three models (`EEGNet`, `LMDA`, `GCN`) as the 50Hz/100Hz counterparts.

## 11. `Foraging/scripts/code.py`

This script is a batch processing utility for raw EEG files.

**Key Features:**
*   **Data Input:** Scans a folder (`Downloads/eegdata_all`) for `.set` files.
*   **Preprocessing:** Uses `mne` to:
    *   Load raw data.
    *   Apply bandpass filter (0.5 - 40 Hz).
    *   Apply notch filter (50 Hz).
    *   Extract events based on annotations.
    *   Create epochs (-0.2 to 0.8s).
*   **Parallel Processing:** Uses `concurrent.futures.ThreadPoolExecutor` to process files in parallel.
*   **Output:** Saves epochs as `.fif` files in `processed_data1`.

## 12. `Foraging/eeg-gnn-ssl/code.py`

This script implements a **Spatio-Temporal GNN** with Graph Chebychev Convolutions (`ChebConv`) and a Gated Recurrent Unit (GRU).

**Key Features:**
*   **Graph Visualization:** Includes detailed code to visualize the graph structure and correlation heatmap for Stay/Leave epochs using `networkx` and `matplotlib`.
*   **Model:** `SpatioTemporalGNN`.
    *   Spatial: `ChebConv` layers (K=2) to capture local neighborhood information.
    *   Temporal: `GRU` layer to model time dynamics of the graph representation.
*   **Training:** 5-Fold Stratified Cross-Validation.
*   **Metrics:** Accuracy, AUC, F1, and Training Loss.

## 13. `Foraging/EEGGNN_ENV1/code.py`

This script is specialized for analyzing a specific environment (ENV1) and also includes logic for ENV2.

**Key Features:**
*   **Robust Data Loading:** `load_env_data` is designed to be robust, handling variable file lengths by padding or truncating to a target time. It filters files based on 'env1' or 'env2' in the filename.
*   **Downsampling:** Supports temporal downsampling of the input data.
*   **Model:** `EEGGNN` with `GINConv` (same as other EEGGNN scripts).
*   **Process:** Loads ENV1, trains/evaluates. Then loads ENV2, trains/evaluates.
*   **Oversampling:** Uses graph-level oversampling.

## 14. `Foraging/ICLR-With-Class-weighing/code.py`

This script is an evolution of `Foraging/ICLR/code.py`, adding **Class Weighting** to handle imbalance.

**Key Features:**
*   **Class Weights:** Calculates weights inversely proportional to class frequencies (`w_stay`, `w_leave`).
*   **Loss Function:** Uses `nn.CrossEntropyLoss(weight=class_weights)`.
*   **Evaluation:** Includes detailed threshold tuning.
    *   Iterates through classification thresholds (0.1 to 0.9) to find the best F1-score for the 'Leave' class.
    *   Reports Precision-Recall Curve and Average Precision (AP).
    *   Reports Sensitivity, Specificity, and Precision at the best threshold.

## 15. `Foraging/Frequency-Domain/code.py`

This script serves as a general template for Frequency Domain analysis.

**Key Features:**
*   **Hardcoded Bins:** Sets `freq_bins = 100` directly, rather than calculating from sampling rate and max freq.
*   **Models:** `EEGNet`, `LMDA`, `GCN`.
*   **Workflow:** Standard Load -> FFT -> Split -> Oversample -> Train -> Evaluate workflow seen in the `Frequency-range-XX` scripts.

## 16. `Foraging/EEGGNN/code.py`

This script implements an EEG-based Graph Neural Network.

**Key Features:**
*   **Data Loading:** Loads `X_split_bal_*.npy` files (pre-balanced splits).
*   **Graph Construction:**
    *   Nodes: EEG channels.
    *   Edges: Pearson correlation > 0.8.
*   **Model:** `EEGGNN` (GIN-based) with global mean pooling.
*   **Training:** 10-Fold Cross-Validation.
*   **Accumulated Gradients:** Implements gradient accumulation (`accum_steps = 4`) to simulate larger batch sizes, which is useful when GPU memory is limited.

## 17. `Foraging/LMDANet_K-Fold_Undersampling/code.py`

Similar to the Oversampling version, but this script uses **Undersampling** to balance the classes.

**Key Features:**
*   **Undersampling:** Randomly removes samples from the majority class until the counts match the minority class.
*   **Model:** `LMDA` (Simplified version).
*   **Training:** 5-Fold Stratified Cross-Validation.
*   **Metrics:** Loss, Accuracy, Confusion Matrix, and ROC curves per fold.

## 18. `Foraging/LMDANet_After_proper_epoch_creation_undersampling/code.py`

This script combines dataset creation/splitting with the LMDA-Net model training.

**Key Features:**
*   **Split & Balance:** Splits the raw data into 10 equal parts and then applies `RandomUnderSampler` to each split individually. Saves these balanced splits to `balanced_splits` folder.
*   **Model:** Full `LMDA` implementation (with `EEGDepthAttention`).
*   **Training:** Cross-validation over the 10 splits.
*   **Early Stopping:** Implements early stopping based on validation loss (patience=4).
*   **Scheduler:** Uses `ReduceLROnPlateau` learning rate scheduler.

## 19. `Foraging/EEGGNN_Fully_Connected_Layers/code.py`

This script tests the hypothesis of using a **Fully Connected Graph** for the GNN, rather than thresholding correlations.

**Key Features:**
*   **Graph Construction:** `create_graphs_fully_connected` connects every channel to every other channel (except self-loops).
*   **Model:** `EEGGNN` (GIN-based).
*   **Training:** 10-Fold Cross-Validation on balanced splits.
*   **Hypothesis:** By letting the GNN learn from all possible connections, it avoids potential information loss from thresholding, though it increases computational cost.

## 20. `Foraging/EEGGNN_ENV_Correlation_Coherence_PLV/code.py`

This appears to be a duplicate or very similar version to `EEGGNN_ENV_Correlation_Coherence_PLV_Oversampling/code.py`.

**Key Features:**
*   Comparisons of Correlation, Coherence, and PLV.
*   Separate training for ENV1 and ENV2.
*   **Difference:** This file might not include the `oversample_minority` call in the training loop (need to double check, but the name implies it). *Correction:* Reading the code, it actually **does** include `oversample_minority`. It seems practically identical to the one in the `..._Oversampling` folder.

## 21. `Foraging/EEGGCN_Fully_Connected_Edge_Index/code.py`

This script implements a Graph Convolutional Network (GCN) specifically on fully connected graphs.

**Key Features:**
*   **Graph Construction:** `build_fully_connected_edge_index` creates a static fully connected edge list for all graphs.
*   **Model:** `EEGGCN` using `GCNConv` layers (instead of `GINConv` used in `EEGGNN` scripts).
*   **Data Loading:** Loads from `equal_splits` folder.
*   **Training:** 5-Fold Cross-Validation.
