# 🎙️ Deep Learning for Deepfake Audio Detection

This project focuses on detecting **AI-generated (deepfake) audio** using multiple deep learning architectures. The objective is to build and compare different neural network models that can accurately classify audio samples as **Real** or **Fake**, helping to combat malicious or deceptive AI-generated voice content.

I implemented and experimented with multiple architectures, performed feature engineering, trained the models, and evaluated their comparative performance.

---

## 🚀 Tech Stack

- PyTorch  
- TensorFlow  
- Keras  
- NumPy  
- Pandas  
- scikit-learn  
- Matplotlib  
- librosa  

---

## 📂 Dataset

The dataset used is **DEEP-VOICE: DeepFake Voice Recognition Dataset**, available on Kaggle.

- 56 AI-generated audio samples  
- 8 Real audio samples  
- 11,779 × 26 extracted features (via `librosa`)  

To improve sequential learning performance (especially for recurrent models), I:

- Reprocessed raw audio files  
- Generated **10-second consecutive audio segments**  
- Extracted time-series features suitable for LSTM and Transformer models  

Dataset Link:  
https://www.kaggle.com/datasets/birdy654/deep-voice-deepfake-voice-recognition/

---

## 🧠 Models Implemented

### 1️⃣ LSTM Model

A deep recurrent neural network consisting of 6 layers designed to capture temporal dependencies in audio features.

- Sequential feature modeling  
- Dropout for regularization  
- Fully connected classification layer  

---

### 2️⃣ Transformer Model

A custom Transformer-based architecture for sequence classification.

- Multi-head self-attention  
- Positional encoding  
- Feed-forward layers  
- Improved long-range dependency modeling  

---

### 3️⃣ Wav2Vec2-Based Model

A model built using a pretrained Wav2Vec2 feature extractor with a custom classification head.

- Leveraged pretrained speech representations  
- Fine-tuned on deepfake classification task  
- Achieved best overall performance  

Based on:  
wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations  
https://arxiv.org/pdf/2006.11477

---

## 📊 Performance

All three models were evaluated using classification metrics.

### Observations:

- All models performed competitively  
- LSTM and Transformer achieved similar results  
- Wav2Vec2-based model achieved the highest overall accuracy  

Despite slight differences in preprocessing pipelines, performance across models was relatively close.

---

## ⚙️ Installation

### Requirements

Python >= 3.8

### Clone Repository


Clone the repository locally using

```
git clone https://github.com/Chandrika-Mudhiraj/DEEPFAKE-AUDIO-DETECTION.git

```

Create a virtual environment for dependencies (optional) then install dependencies using

```
pip install -r requirements.txt
```

<!-- 
## ML Pipeline

<img src="images/pipeline.png" alt="ML_Pipeline" width="700"/> -->


## LSTM Model

The LSTM model consist of 6 layers
<br>
<img src='images/lstm-struct.png' height=400>

## Transformer Model
The Transformer model 
<br>
<img src='images/transformer-struct.png' height=400>

## Wav2Vec2 Model

<br>
<img src='images/wav2vec2-struct.png' height=300>




## Performance

The following shows various aspects for each model.

<div align=center>
<img src="images/result.png" alt="ML_Pipeline" height="300"/>
</div>

<br>

### Future Improvements

- Increase dataset size for better generalization

- Apply data augmentation techniques

- Implement cross-dataset validation

- Deploy as a real-time API service

- Integrate explainable AI techniques for interpretability


## Key Contributions

- Implemented and compared three deep learning architectures

- Reprocessed raw audio into structured time-series format

- Built custom training and evaluation pipelines

- Conducted comparative model performance analysis

- Applied both traditional feature extraction (librosa) and pretrained representation learning