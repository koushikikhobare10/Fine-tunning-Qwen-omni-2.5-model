# Multilingual Automatic Speech Recognition using Qwen2.5-Omni

### Fine-Tuning a Multimodal Large Language Model for Speech Recognition and Speaker Attribute Recognition

## 1. Project Overview

This project focuses on developing a multilingual Automatic Speech Recognition (ASR) system using **Qwen2.5-Omni-3B**, a multimodal large language model capable of processing audio and other modalities.

The system is designed to perform speech-to-text transcription for multilingual and low-resource Indian languages. Along with transcription, it incorporates additional prediction modules to identify speaker-related attributes from the audio input.

The implementation was carried out as part of a research internship at **Centre for Development of Advanced Computing (C-DAC), Pune**.

Due to institutional confidentiality requirements, the original implementation code, datasets, and trained model weights are not publicly shared. This repository documents the project's architecture, methodology, technical approach, and sample results.

## 2. Project Objectives

- Adapt a pretrained multimodal language model for multilingual Automatic Speech Recognition.
- Improve speech recognition capabilities for Indian regional and low-resource languages.
- Implement full fine-tuning of the model using Fully Sharded Data Parallel (FSDP).
- Extend the model with auxiliary prediction heads for gender, speaker, and language recognition.
- Develop an integrated pipeline for audio processing, model training, inference, and evaluation.

## 3. Key Features

- **Multilingual Speech Recognition:** Converts spoken audio into text.
- **Gender Recognition:** Predicts the speaker's gender (male/female).
- **Speaker Identification:** Predicts the speaker among the known speaker classes used during training.
- **Language Identification:** Predicts the language of the input speech.
- **Distributed Training:** Uses FSDP to distribute model parameters across multiple GPUs.
- **Evaluation:** Measures transcription performance using Word Error Rate (WER) and evaluates classification tasks using accuracy.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Model loading and training |
| Qwen2.5-Omni-3B | Pretrained multimodal model |
| PyTorch FSDP | Distributed model training |
| Hugging Face Datasets | Dataset handling |
| Librosa | Audio loading and preprocessing |
| NumPy | Numerical operations |
| Evaluate | Model evaluation |
| NVIDIA A100 GPUs | Distributed training hardware |
| AI-Assisted Development Tools | Claude Code, OpenAI Codex, DeepSeek, and ChatGPT for AI-assisted development, code understanding, debugging, and documentation |

## 5. System Architecture

The system consists of a shared multimodal backbone and three auxiliary classification heads.

### Main Components

**1. Audio Input**

- Accepts speech recordings in WAV format.
- Audio is converted to mono format.
- Sampling rate is standardized to 16 kHz.

**2. Audio Processing and Feature Extraction**

- The Qwen2.5-Omni processor prepares the audio input.
- Audio is converted into model-compatible representations.
- Text prompts are provided to guide the speech recognition task.

**3. Qwen2.5-Omni Thinker Model**

- The pretrained Qwen2.5-Omni Thinker model serves as the primary backbone.
- It processes audio representations and learns to generate corresponding text transcriptions.
- The model is adapted through full fine-tuning.

**4. Auxiliary Prediction Heads**

Three additional classification heads are connected to the shared model representation:

- Gender Head: Predicts male or female.
- Speaker Head: Identifies the speaker from known speaker classes.
- Language Head: Predicts the spoken language.

**5. Output Generation**

The system produces:
- Transcribed text.
- Predicted gender.
- Predicted speaker.
- Predicted language.

## 6. Implementation Workflow

The project follows the workflow described below.

### Step 1: Dataset Preparation

- Audio recordings and their corresponding transcriptions are prepared.
- Audio metadata includes speaker and language information.
- Audio is standardized to 16 kHz and mono format.
- Speaker and language labels are mapped to numerical class IDs.
- Training and validation datasets are prepared.

### Step 2: Model Initialization

- Load the pretrained Qwen2.5-Omni processor.
- Load the Qwen2.5-Omni Thinker model.
- Enable full fine-tuning by making model parameters trainable.
- Initialize the three auxiliary classification heads.

### Step 3: Audio and Text Processing

- Load audio samples and their corresponding transcripts.
- Prepare task instructions using text prompts.
- Apply the model's chat template to format audio-text conversations.
- Generate input tokens and audio features.
- Apply padding and label masking to prepare batches for training.

### Step 4: Full Fine-Tuning using FSDP

The model is fine-tuned using **Fully Sharded Data Parallel (FSDP)**.

FSDP distributes model parameters, gradients, and optimizer states across multiple GPUs, making it possible to train large models with distributed computing resources.

Key concepts involved:

- Full Model Fine-Tuning.
- Multi-GPU Distributed Training.
- BF16 Mixed Precision.
- Gradient Accumulation.
- Cosine Learning Rate Scheduling.
- Checkpoint Saving and Resuming.

### Step 5: Auxiliary Head Training

The shared model representation is used by three additional classification heads.

- Gender Head learns gender classification.
- Speaker Head learns speaker classification.
- Language Head learns language classification.

The classification heads are trained jointly with the main ASR model.

### Step 6: Combined Loss Calculation

The overall training objective combines the ASR loss and the three auxiliary classification losses.

**Total Loss = ASR Loss + 0.3 × Gender Loss + 0.3 × Speaker Loss + 0.3 × Language Loss**

Cross-entropy loss is used for the classification tasks.

This joint training approach enables the model to learn speech transcription and speaker-related attributes together.

### Step 7: Model Saving

- Training checkpoints are saved periodically.
- Auxiliary classification heads are saved separately.
- The final model and processor are saved after training.
- Checkpoints support resuming interrupted training.

### Step 8: Inference

During inference:

1. Load the fine-tuned model and processor.
2. Load the three trained auxiliary heads.
3. Provide a new audio recording.
4. Generate the speech transcription.
5. Extract the model's hidden representations.
6. Pass the shared representation through the auxiliary heads.
7. Obtain gender, speaker, and language predictions.

### Step 9: Evaluation

The model is evaluated on validation audio samples.

The following metrics are considered:

| Task | Evaluation Metric |
|---|---|
| Speech-to-Text Transcription | Word Error Rate (WER) |
| Gender Recognition | Accuracy |
| Speaker Identification | Accuracy |
| Language Identification | Accuracy |

## 7. Overall Pipeline

```text
             Audio Input
                  |
                  v
          Audio Preprocessing
           (Mono, 16 kHz)
                  |
                  v
         Qwen2.5-Omni Processor
                  |
                  v
        Qwen2.5-Omni Thinker
          (Full Fine-Tuning)
                  |
                  v
           Shared Representation
                  |
           +------+------+------+
           |      |      |
           v      v      v
        Gender Speaker Language
         Head    Head    Head
           |      |      |
           v      v      v
        Gender Speaker Language
       Prediction Prediction Prediction

                  |
                  v
           ASR Text Generation
                  |
                  v
            Final Results
```

## 8. Sample Results

<img width="1316" height="741" alt="image" src="https://github.com/user-attachments/assets/c3cc838e-1e08-48a6-8f7f-45ae6c27d85f" />

<img width="1295" height="730" alt="image" src="https://github.com/user-attachments/assets/a0066f69-d393-44fb-8977-b8b8cb5e889d" />


## 9. Challenges and Learning Outcomes

During this project, the following technical challenges and concepts were explored:

- Working with a large multimodal language model.
- Understanding the internal architecture of Qwen2.5-Omni.
- Adapting a pretrained model for multilingual speech recognition.
- Managing GPU memory during full fine-tuning.
- Implementing distributed training using FSDP.
- Designing multiple auxiliary classification heads.
- Combining multiple learning objectives into a single training process.
- Handling audio preprocessing, tokenization, and label masking.
- Evaluating speech recognition and classification performance.

## 10. Confidentiality Notice

This repository provides a high-level technical overview of a research project undertaken at C-DAC, Pune.

The original source code, internal datasets, trained checkpoints, and restricted implementation details are not included because of institutional confidentiality requirements.

The repository is intended to demonstrate the project's technical approach, architecture, workflow, and learning outcomes without disclosing proprietary implementation materials.

## 11. Acknowledgements

I would like to express my gratitude to **C-DAC, Pune**, for providing the opportunity to work on this research project and gain practical experience in multimodal AI, multilingual speech recognition, and distributed deep learning.
