# Real-Time Network Anomaly Detection for Industrial IoT (CIC IIoT 2025)

A modular, leakage-free deep learning pipeline for real-time network anomaly detection in Industrial Control Systems (ICS) and Industrial IoT (IIoT) environments. This project implements and systematically compares three compact sequence classifiers—**Stacked GRU**, **Hybrid GRU-CNN**, and **CNN-LSTM**—evaluated on the **CIC IIoT 2025** benchmark dataset.

## Authors
* **Shubh Pratap Singh Parihar** — Dept. of Computer Science and Engineering, Bennett University
* **Harshiv Batra** — Dept. of Computer Science and Engineering, Bennett University
* **Dr. Kumar Saurabh** — Dept. of Computer Science and Engineering, Bennett University

---

## Repository Structure

```text
├── Code.ipynb                                      # End-to-end training, preprocessing, and evaluation notebook
├── IEEE_format.pdf                                 # Research paper formatted in IEEE Conference (IEEEtran) style
├── Springer_format.pdf                             # Research paper formatted in Springer (LNCS) style
├── Real-Time IIoT Anomaly Detection.pptx           # Project presentation slides
├── A-comparison-of-onshore-oil-and-ga...pdf        # Reference literature on critical infrastructure reliability
└── README.md                                       # Project documentation
```

*(Note: The raw dataset archive `all_attack_benign_samples.tar.xz` can be downloaded directly from the [Canadian Institute for Cybersecurity (UNB)](https://www.unb.ca/cic/datasets/).)*

---

## Six-Stage Pipeline Architecture

1. **Multi-Rate Flow Ingestion:** Unpacks 20 CSV files (`10` attack, `10` benign) spanning 1-second to 10-second flow aggregation windows (`685,671` total records: `58.4%` benign, `41.6%` attack).
2. **Feature Curation & Sanitization:** Removes packet-level and host identifiers (IPs, MAC addresses, timestamps, Flow IDs, UUIDs) and constant columns to prevent host memorisation and data leakage, retaining **$D = 67$** non-zero variance numeric flow features.
3. **Stratified Dataset Partitioning:** Splits cleaned records into **70% Train** (`479,969`), **15% Validation** (`102,851`), and **15% Test** (`102,851`) partitions with `seed = 42`.
4. **Leakage-Free Preprocessing:** Fits median `SimpleImputer` and z-score `StandardScaler` strictly on the training split before transforming validation and test partitions.
5. **Sliding-Window Sequence Construction:** Converts tabular flows into overlapping temporal windows of length **$T = 20$** and stride **$s = 1$** (`(20, 67)` tensors), applying balanced class weights ($w_0 = 0.8557$, $w_1 = 1.2029$).
6. **Model Training & Real-Time Evaluation:** Trains compact architectures (`< 520 KB` memory footprint) using Adam ($\text{lr} = 10^{-3}$), `ReduceLROnPlateau`, and `EarlyStopping` ($\text{patience} = 7$).

---

## Model Comparison & Test-Set Results

Evaluated across **102,832** held-out test sequences (`60,091` benign, `42,741` attack):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FPR | Inference (ms/seq) | Params | Footprint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stacked GRU** | **0.9520** | **0.9936** | 0.8903 | **0.9391** | **0.9697** | **0.9709** | **0.0041** | **0.0270** | **117,121** | **457.50 KB** |
| **Hybrid GRU-CNN** | 0.9515 | 0.9922 | **0.8904** | 0.9385 | 0.9696 | 0.9709 | 0.0050 | 0.0274 | 129,729 | 506.75 KB |
| **CNN-LSTM** | 0.9500 | 0.9904 | 0.8884 | 0.9366 | 0.9675 | 0.9694 | 0.0062 | 0.0290 | 132,929 | 519.25 KB |

### Key Takeaways
* **Sub-Millisecond Edge Suitability:** All three models occupy ~0.5 MB and achieve batched inference latencies under `0.03 ms` per sequence (`> 34,000` sequences/sec).
* **Low False-Alarm Rate:** The Stacked GRU model achieves `99.36%` attack precision with a `0.41%` false-positive rate (`245` false alarms out of `60,091` benign sequences), minimizing operational disruption in OT/SCADA environments.

---

## Quickstart

### 1. Environment Setup
The experiments were developed in Python using TensorFlow `2.20.0` and Scikit-learn:

```bash
pip install tensorflow numpy pandas scikit-learn matplotlib seaborn
```

### 2. Running the Notebook
1. Download `all_attack_benign_samples.tar.xz` from the [CIC IIoT 2025 Dataset](https://www.unb.ca/cic/datasets/) repository and place it in your working directory.
2. Open `Code.ipynb` in Jupyter Notebook, VS Code, or Kaggle.
3. Run all cells sequentially to execute data ingestion, preprocessing, model training, and evaluation plots.

---

## References
1. F. Zare, P. Mahmoudi-Nasr, and R. Yousefpour, *"A real-time network based anomaly detection in industrial control systems,"* International Journal of Critical Infrastructure Protection, vol. 45, 100676, 2024.
2. Y. Shen and W. Zhou, *"A comparison of onshore oil and gas transmission pipeline incident statistics in Canada and the United States,"* International Journal of Critical Infrastructure Protection, vol. 45, 100679, 2024.
3. Canadian Institute for Cybersecurity, *"CIC IIoT 2025 Dataset,"* University of New Brunswick.
