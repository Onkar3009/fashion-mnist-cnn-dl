# Clothing Image Classifier

A two-layer CPU CNN learns from Fashion-MNIST. Each padded 3×3 convolution is followed by ReLU and 2×2 max pooling. The feature maps go from 1×28×28 to 12×14×14 to 24×7×7. A linear layer predicts ten logits. Training uses cross-entropy and Adam.

## Files and data flow

src/dl_pipeline.py downloads checksum-verified Fashion-MNIST files to data/FashionMNIST, trains on 30,000 seeded examples for four epochs and tracks loss and accuracy on 5,000 separate validation examples. It exports one test image per class in data/samples, weights in models/fashion_cnn.pth and curves in models/dl_history.json. app.py loads the weights once and applies the same grayscale input scaling to samples and uploads. The initial training run needs internet access or cached dataset files. Training time and accuracy depend on the CPU and run.

The training entry point is `train.py`. The Streamlit entry point is `app.py`. Dependencies are listed in `requirements.txt`, and `.streamlit/config.toml` defines the black-and-purple theme.

## Run on Windows

Open PowerShell in this repository. Use a 64-bit Python installation. The explicit interpreter path works without activating the environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed by Streamlit. Subsequent sessions can skip installation and training after artifacts exist.

## Measured CPU run

Four epochs on 30,000 training images took 23.84 seconds including validation. Final accuracy on 5,000 held-out validation images was 86.28%.
