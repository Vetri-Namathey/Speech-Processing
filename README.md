# Acoustic-Aware Fusion Architecture for Dysarthria Classification

## Project Overview

This project extends prior research using Parameter-Efficient Fine-Tuning (LoRA) on wav2vec 2.0 for dysarthria detection and severity classification. The goal is to build a dual-pathway fusion architecture that combines a fine-tuned deep learning model with classical acoustic signal processing, using the UA-Speech dataset of dysarthric and healthy control speech.

## Base Paper

Javanmardi, F., Tirronen, S., Kodali, M., Kadiri, S. R., and Alku, P. Wav2vec-based Detection and Severity Level Classification of Dysarthria from Speech. ICASSP 2023.

The base paper uses a frozen wav2vec 2.0 model as a feature extractor with an SVM classifier. Layer 1 embeddings perform best for detection, and final layer embeddings perform best for severity classification. This project addresses the limitation that a frozen, purely latent-space model offers no clinical interpretability and cannot adapt to pathological speech traits.

## Novelty

A multi-modal acoustic-aware fusion architecture that replaces the single-stream frozen wav2vec approach with a dual-pathway network.

Deep Pathway: wav2vec 2.0 fine-tuned using LoRA on the self-attention layers, producing a 768-dimensional latent embedding.

Acoustic Pathway: MFCC features processed through a lightweight 1D convolutional neural network, producing a deterministic physical embedding.

Fusion Mechanism: the two embeddings are concatenated and passed through a final classification head for both detection and severity level prediction.

## Dataset

UA-Speech database of dysarthric speech, consisting of 765 isolated words per speaker recorded across three blocks (B1, B2, B3), captured by an eight-microphone array at 16 kHz.

Following the base paper protocol, this project uses microphone channel 6 (M6) only, across all three blocks and all word categories, with no word-type filtering.

Confirmed speaker composition after data verification: 28 total speakers.

Thirteen healthy controls: CF02, CF03, CF04, CF05, CM01, CM04, CM05, CM06, CM08, CM09, CM10, CM12, CM13.

Fifteen dysarthric speakers: F02, F03, F04, F05, M01, M04, M05, M07, M08, M09, M10, M11, M12, M14, M16.

Severity mapping for the fifteen dysarthric speakers:

Very Low: M01, M04, F03, M12

Low: M07, F02, M16

Mid: M05, M11, F04

High: M09, M14, M10, M08, F05

## Data Verification Notes

The original exploratory scan produced an inconsistent speaker and microphone channel count due to a filename parsing defect. The microphone channel extraction logic searched for the first underscore separated filename token starting with the letter M, which incorrectly matched male dysarthric speaker IDs such as M01 before reaching the actual trailing microphone channel token. This was corrected by extracting the microphone channel positionally from the final token of each filename.

The corrected scan also excludes macOS resource fork duplicate files, identifiable by a leading underscore period prefix, which were present in equal number to the valid audio files in the extracted archive.

After correction, all 28 ground truth speakers are present with no spurious or missing IDs. Every speaker has exactly 765 words available on channel M6, with no incomplete speakers.

## Pipeline Summary

Total M6 utterances: 21,420, consisting of 11,475 dysarthric and 9,945 healthy control samples.

Detection task: Leave One Speaker Out cross validation across all 28 speakers, consistent with the base paper protocol.

Severity task: balanced to three speakers per severity class by excluding M12, M08, and F05, yielding 12 speakers and 81 leave one speaker per class out iterations, consistent with the base paper protocol. This exclusion set is an assumption made in the absence of an explicit list in the base paper and should be confirmed against team requirements before being treated as final.

## Preprocessing

Audio is resampled to 16 kHz mono, silence is trimmed using voice activity detection, and each utterance is padded or truncated to a fixed four second window.

MFCC features are computed with 13 coefficients plus delta and delta delta coefficients, yielding a 39-dimensional feature vector per frame, matching the baseline feature representation used in the base paper.

A unified dataset class returns the raw waveform, the MFCC tensor, the binary detection label, the four class severity label, and the speaker ID for each sample, ensuring both pathways are trained on identical underlying audio and splits.

## Repository Structure

Data scanning and verification: filename parsing, speaker and group classification, microphone channel extraction, and severity labeling.

Preprocessing utilities: resampling, silence trimming, fixed length padding, and MFCC extraction.

Dataset class: UASpeechDataset, returning waveform and MFCC tensors alongside detection and severity labels.

Split generation: Leave One Speaker Out fold generation for detection and balanced leave one speaker per class out fold generation for severity classification.

## Current Status

Data pipeline and preprocessing: complete and verified.

Deep Pathway, wav2vec 2.0 with LoRA adapters on self attention layers, producing a 768-dimensional embedding: not yet started.

Acoustic Pathway, one dimensional convolutional network processing MFCC input into a dense embedding: MFCC features are available from the dataset class, the convolutional model itself is not yet built.

Fusion Architect, concatenation of both embeddings, joint training loop, and hyperparameter optimization: not yet started.

Signal Analyst, spectrogram and MFCC error analysis on heavily slurred syllables: dependent on a trained fusion model and not yet started.

