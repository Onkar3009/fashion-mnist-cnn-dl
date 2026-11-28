"""Download Fashion-MNIST, train a small CPU network and classify grayscale images."""
import gzip
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SAMPLES = ROOT / "data/samples"
CLASSES = ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
FILES = {"train-images-idx3-ubyte":"8d4fb7e6c68d591d4c3dfef9ec88bf0d",
         "train-labels-idx1-ubyte":"25c81989df183df01b3e8a0aad5dffbe",
         "t10k-images-idx3-ubyte":"bef4ecab320f06d8554ea6380940ec79",
         "t10k-labels-idx1-ubyte":"bb300cfdad3c16e7a12a480ee83cd310"}

def records(name):
    # Validate the compressed dataset before treating its bytes as labeled examples.
    path = ROOT/"data/FashionMNIST"/(name+".gz")
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest()!=FILES[name]:
        with urlopen("https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"+path.name,timeout=90) as response:
            data = response.read()
        if hashlib.md5(data).hexdigest()!=FILES[name]:
            raise ValueError("Incomplete or unexpected Fashion-MNIST download")
        path.write_bytes(data)
    images = "images" in name
    with gzip.open(path,"rb") as stream:
        stream.read(16 if images else 8)
        array = np.frombuffer(stream.read(),dtype=np.uint8).copy()
    return torch.from_numpy(array.reshape(-1,1,28,28) if images else array)

def network():
    return nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Conv2d(12,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Flatten(),nn.Linear(24*7*7,10))

def epoch(net, batches, optimizer=None):
    net.train(optimizer is not None)
    total = correct = loss_sum = 0
    with torch.set_grad_enabled(optimizer is not None):
        for x,y in batches:
            logits = net(x.float()/255)
            loss = nn.functional.cross_entropy(logits,y.long())
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += len(y)
            loss_sum += loss.item()*len(y)
            correct += (logits.argmax(1)==y).sum().item()
    return loss_sum/total, correct/total

def train(epochs=4):
    torch.manual_seed(42)
    torch.set_num_threads(min(os.cpu_count() or 1,4))
    x,y = records("train-images-idx3-ubyte"),records("train-labels-idx1-ubyte")
    # Reserve validation examples before sampling the compact training set.
    order = torch.randperm(len(y))
    def batches(ids,shuffle):
        return DataLoader(TensorDataset(x[ids],y[ids]),batch_size=128,shuffle=shuffle)
    fit,valid = batches(order[5000:35000],True),batches(order[:5000],False)
    net = network()
    opt = torch.optim.Adam(net.parameters(),lr=.002)
    history = []
    start = time.perf_counter()
    for i in range(epochs):
        loss,acc = epoch(net,fit,opt)
        vl,va = epoch(net,valid)
        history.append(dict(epoch=i+1,train_loss=loss,validation_loss=vl,train_accuracy=acc,validation_accuracy=va))
        print(history[-1],flush=True)
    elapsed = time.perf_counter()-start
    tx,ty = records("t10k-images-idx3-ubyte"),records("t10k-labels-idx1-ubyte")
    SAMPLES.mkdir(parents=True,exist_ok=True)
    for i in range(10):
        idx = (ty==i).nonzero()[0].item()
        Image.fromarray(tx[idx,0].numpy()).save(SAMPLES/f"{i}.png")
    MODELS.mkdir(exist_ok=True)
    torch.save(net.state_dict(),MODELS/"fashion_cnn.pth")
    (MODELS/"dl_history.json").write_text(json.dumps(dict(history=history,training_seconds=elapsed),indent=2))

@torch.inference_mode()
def predict(net,image):
    gray = image.convert("L").resize((28,28),Image.Resampling.LANCZOS)
    tensor = torch.from_numpy(np.array(gray)).float().reshape(1,1,28,28)/255
    return gray,net(tensor).softmax(1)[0].tolist()
