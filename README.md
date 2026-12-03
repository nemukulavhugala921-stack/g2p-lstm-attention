
# Grapheme-to-Phoneme Conversion Using LSTM Encoder–Decoder Models

A PyTorch implementation of recurrent encoder–decoder architectures for grapheme-to-phoneme (G2P) conversion, exploring fixed-context and attention-based approaches.

## Project Overview

This project investigates how sequence-to-sequence neural networks can convert written words (graphemes) into their corresponding phoneme sequences.

Using the CMU Pronouncing Dictionary, three encoder–decoder configurations were implemented and evaluated:

1. **No Context:** A bottleneck baseline without an explicit context vector.
2. **Fixed Context:** A fixed context vector passed from the encoder to the decoder.
3. **Attention:** A dynamic context vector generated using dot-product attention over encoder hidden states.

The models were implemented in PyTorch using custom LSTM cells rather than the built-in `nn.LSTM` module.

## Model Performance

The attention-based architecture achieved the strongest test performance among the three configurations.

| Architecture | Test PER | Word Accuracy |
|---|---:|---:|
| No Context | 0.1359 | 56.72% |
| Fixed Context | 0.1401 | 56.34% |
| Attention | **0.1230** | **58.14%** |

**Best result:** 58.14% test word accuracy using dot-product attention.

## Technical Implementation

- Custom LSTM cell implementation
- Encoder–decoder sequence modelling
- Fixed-context and attention-based architectures
- Dot-product attention mechanism
- Sequence preprocessing and tokenisation
- Model training and evaluation
- Phoneme Error Rate (PER) and word-level accuracy
- Training visualisations and attention heatmaps

## Repository Structure

```text
g2p-lstm-attention/
├── lstm.ipynb
├── README.md
└── Report.pdf
```

## Dataset

The project uses the CMU Pronouncing Dictionary dataset.

The training, validation and test CSV files must be placed in a directory named `data/`, alongside the notebook:

```text
data/
├── g2p_train.csv
├── g2p_val.csv
└── g2p_test.csv
```

The dataset files are not included in this repository. Obtain them from the appropriate course-provided source.

## Environment and Dependencies

The notebook was developed using Python 3 in Google Colab, with GPU acceleration.

Required libraries:

- PyTorch
- NumPy
- Pandas
- Matplotlib
- Seaborn
- tqdm
- editdistance

Install dependencies using:

```bash
pip install torch numpy pandas matplotlib seaborn tqdm editdistance
```

## Running the Project

1. Clone this repository.
2. Obtain the required dataset files.
3. Place the CSV files inside the `data/` directory.
4. Open `lstm.ipynb` in Google Colab or a compatible Jupyter environment.
5. Install the required dependencies.
6. Execute the notebook cells to run preprocessing, training and evaluation.

## Academic Context

This project was completed as part of CSC3042F Assignment 2 at the University of Cape Town.

The implementation, experiments and analysis were developed in the context of the course assignment.

## AI Usage

AI tools (Gemini and Claude) were used for assistance with minor debugging, clarifying PyTorch and LSTM concepts, dataset-loading suggestions, and feedback on report structure and readability.

The model implementation, experiments, analysis, and final report were completed and reviewed by the author.