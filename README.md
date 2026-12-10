# Character-Level Language Models

[![CI](https://github.com/yoav-es/base-gpt/actions/workflows/ci.yml/badge.svg)](https://github.com/yoav-es/base-gpt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)

A small PyTorch project for learning how language models work. It is designed
to train character-level models on any compatible plain-text dataset you
provide, rather than being tied to one corpus. It builds up from a bigram
model, through single-head and multi-head causal self-attention, to a small
GPT (stacked transformer blocks). The default configuration trains and
compares all four. WikiText-103 is one example dataset.

Based on a Codecademy course project, which follows Andrej Karpathy's lecture
[Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).
Added here: the GPT blocks, the model comparison, the streaming data
preparation, Intel GPU support and the tests.

## What the program does

1. Reads your training and validation text files.
2. Lowercases the text and removes characters outside the vocabulary defined
   in `utils.py`.
3. Builds a character vocabulary from the training split and encodes the
   corpus as compact token IDs.
4. Trains either the selected model or all four models when `model` is set to
   `compare`.
5. Logs training and validation loss and character-level perplexity during
   training. Comparison mode also logs a validation-metric summary for all
   four models; single-model mode generates and logs a text sample afterward.

The program uses training and validation splits; it does not currently load a
test split.

## Program flow

```mermaid
flowchart TD
    A[main.py] --> B[Read config.json]
    A --> C[Read training and validation files]
    C --> D[utils.py: build vocabulary and encode]
    D --> E[Training and validation token IDs]
    E --> F{Model setting}
    F -->|compare| G[Train bigram, single-head, multi-head, and GPT]
    G --> H[Log validation loss, perplexity, and training time]
    F -->|one model| I[Train selected model]
    I --> J[Log training and validation loss and perplexity]
    I --> K[Generate configured text sample]
    K --> L[Log generated text]
    G -. attention models .-> M[head.py: causal attention layers]
    I -. attention models .-> M
```

## Project files

```text
main.py               Load settings and data, then train, compare, or generate
model.py              Bigram, single-head, multi-head, and GPT model classes
head.py               Single and multi-head causal self-attention layers
utils.py              Text encoding, batches, loss estimation, and training
config.json           Model selection and training settings
requirements.txt      Runtime dependencies
requirements-dev.txt  Test dependencies
data/                 Place your training and validation text files here
```

## Get the project

Clone the repository and move into the project directory:

```powershell
git clone https://github.com/yoav-es/base-gpt.git
cd base-gpt
```

## Requirements and setup

Python 3.9 or later, NumPy, and PyTorch are required. From the project
directory, create and activate a virtual environment, then install the runtime
dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the program from the project directory after activating the environment:

```powershell
python main.py
```

### Preparing text data

No particular corpus is required or included in this repository. Choose a
plain-text source and prepare separate training and validation files. Place
both files directly in `data/`, then set their filenames in `config.json`
using `train_file` and `validation_file`. For example, with files named
`train.txt` and `valid.txt`, set those options to `"train.txt"` and
`"valid.txt"`.

Startup checks that both configured files exist in `data/` and reports the
missing filename(s) before training starts.

The training file defines the character vocabulary. Every character that
remains after preprocessing in the validation file must also appear in the
training file; otherwise loading the data reports an error. Preprocessing
lowercases the text and removes characters outside the supported character
set described below. Keep the source's terms and license requirements in
mind. Corpus files under `data/` are gitignored, so they stay local and must
be obtained separately on each computer.

For example, WikiText-103 is one possible source. Its dataset information and
downloads are available on the
[dataset page](https://developer.ibm.com/exchanges/data/all/wikitext-103/) and
[archive link](https://dax-assets-dev.s3.us-south.cloud-object-storage.appdomain.cloud/dax-wikitext-103/1.0.0/wikitext-103.tar.gz).
If using it, place the training and validation splits in `data/` and use their
filenames in `config.json`.

### Running the tests

Install the development dependencies and run the test suite:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests use small temporary text files and synthetic token streams; they do not
train on a full corpus. The CUDA integration check is skipped when CUDA is
unavailable.

With `device` set to `auto`, the script selects an NVIDIA GPU (CUDA) when
available, then an Intel GPU (XPU), and otherwise the CPU. You can also
explicitly select `cpu`, `cuda` or `xpu`.
Training can take a while, especially on CPU. Timestamped progress messages,
loss values, device selection, the CPU or GPU model name, and generated text
are logged to the terminal. The PyTorch log also reports whether CUDA is
available in the active environment.

### Running on an NVIDIA GPU

PyTorch must be installed with a CUDA-enabled build, and the NVIDIA driver
must support that build. The `torch` entry in `requirements.txt` declares the
dependency, but does not guarantee that the installed build can use CUDA.
Use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/)
to choose the Windows, pip, and CUDA options appropriate for the machine; use
the selected command to install or replace PyTorch in the project's activated
virtual environment. Installing the generic project requirements alone may
not install a build that recognizes the GPU.

Check what the active Python environment can see:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected')"
```

With `"device": "auto"`, training uses CUDA if `torch.cuda.is_available()`
returns `True`; otherwise it logs that it is using the CPU. Set
`"device": "cuda"` in `config.json` to require CUDA and stop with an error
instead of silently running on CPU. `main.py` logs the PyTorch version, CUDA
build, CUDA availability, and the selected CPU or GPU model.

### Running on an Intel GPU (Arc, or Core Ultra graphics)

Since PyTorch 2.5, Intel GPUs are supported by PyTorch itself, as the `xpu`
device, on Windows and Linux. This replaces the older, separate Intel
Extension for PyTorch (IPEX) and DirectML routes; you need neither. Install
the XPU build of PyTorch in the activated virtual environment (check the
[PyTorch installation selector](https://pytorch.org/get-started/locally/) for
the current command):

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/xpu
```

Then check that it sees the GPU:

```powershell
python -c "import torch; print('XPU available:', torch.xpu.is_available()); print('GPU:', torch.xpu.get_device_name(0) if torch.xpu.is_available() else 'not detected')"
```

With `"device": "auto"`, training then runs on the Intel GPU; `"device": "xpu"`
requires it and stops with an error if it is unavailable. An integrated GPU
shares memory, power and cooling with the CPU and also draws the screen, so
the computer can feel sluggish while training. A lower `eval_iters` and a
smaller `block_size` reduce the load.

## How text is prepared

The program reads the configured training and validation files as existing
corpus splits; it does not split the training file again. The training file
is read to build the vocabulary and encode the training data. The validation
file is encoded using that same vocabulary.

Data is processed a line at a time and stored as one-byte token IDs to avoid
constructing a large Python list of integers for the training corpus. Batches
are converted to PyTorch `long` tensors when sampled, as required for embedding
lookups.

Text preprocessing lowercases characters and preserves letters, whitespace,
and the punctuation specified by the cleaner in `utils.py`. Other characters,
including digits, are removed.

## Configuration

`config.json` controls the training loop:

- `model`: `bigram`, `single_head`, `multi_head`, `gpt`, or `compare` to run
  all four models in sequence.
- `optimizer`: `adam` or `adamw`.
- `device`: `auto`, `cpu`, `cuda` (NVIDIA GPU), or `xpu` (Intel GPU).
- `seed`: random seed used to initialize the run.
- `train_file` / `validation_file`: corpus filenames inside `data/`.
- `max_new_tokens`: number of characters to generate after training.
- `batch_size`: sequences sampled per training step.
- `block_size`: characters in each input sequence.
- `n_embd`: width of token and position embeddings.
- `n_head`: number of parallel causal attention heads for `multi_head`.
  and `gpt`. `n_embd` must be divisible by `n_head`.
- `n_layer`: number of transformer blocks stacked in `gpt`.
- `learning_rate`: selected optimizer's learning rate.
- `max_iters`: number of training steps.
- `eval_interval`: steps between loss reports.
- `eval_iters`: batches averaged for each loss report. Each report costs
  `2 × eval_iters` forward passes, so keep it small relative to
  `eval_interval`; 20 gives stable numbers here.

## Models

`gpt` is the full model: character and position embeddings, then `n_layer`
transformer blocks, then a final LayerNorm and the output layer. Each block
does two things, each wrapped in a residual connection (`x = x + ...`) with
LayerNorm before it:

1. **Multi-head attention**: each position gathers information from earlier
   positions (communication).
2. **Feed-forward**: a small two-layer network, 4× wider in the middle,
   processes each position on its own (computation).

The residual connections let gradients flow straight through the stack, and
LayerNorm keeps values in a stable range; together they are what make
stacking more blocks improve the model instead of making it harder to train.
The simpler models below are the same idea with pieces missing, which the
comparison makes visible.

The `multi_head` model combines character and position embeddings, then
processes them with multiple causal attention heads in parallel. Each head
learns a different query, key, and value projection; their outputs are
concatenated and projected back to the embedding width. The causal mask
prevents a position from looking at future characters.

`SingleHeadLanguageModel` and `BigramLanguageModel` remain in `model.py` as
simpler alternatives. Change the `model` setting in `config.json` to select
one when running the program. Set it to `compare` to train all four with the
same configured training and evaluation settings and log validation loss,
character-level perplexity, and training time for each. Comparison mode does
not generate a text sample; single-model mode does.

## Results

One `compare` run with the settings in `config.json` (5,000 steps each,
batch 64, context 128, `n_embd` 128, 4 heads, 4 GPT layers, seed 1337) on
WikiText-103: 524 million training characters, 1.1 million validation
characters, 44 distinct characters. It ran on a laptop CPU with 12 threads;
no GPU.

| Model | Parameters | Validation loss | Validation perplexity | Training time |
|---|---:|---:|---:|---:|
| bigram | 1,936 | 2.402 | 11.05 | 10 s |
| single_head | 76,844 | 2.292 | 9.89 | 68 s |
| multi_head | 93,356 | 1.989 | 7.31 | 112 s |
| gpt | 819,500 | 1.331 | 3.78 | 23 min |

How to read it:

- Perplexity is roughly how many characters the model is still choosing
  between at each step. Guessing uniformly among the 44 characters gives 44;
  the untrained attention models start at 44–48 (the bigram at 80).
- Looking back at earlier characters (attention) helps: single-head beats the
  bigram, which only sees the current character.
- Several heads help more than one, for almost the same parameter count.
- The GPT model (stacked attention blocks with feed-forward layers, residual
  connections and layer norm) halves the perplexity again, with about 9 times
  the parameters and about 12 times the training time of multi-head.
- Training and validation loss stay close for every model (validation is even
  slightly lower), so none of them overfits in 5,000 steps. The GPT validation
  loss was still falling at the end; a longer run would improve it.

Timings are from one machine that was also in normal use; compare them with
each other, not across computers.

## What happens during training

The corpus is treated as a long stream of character IDs. For each training
batch, `get_batch` picks random starting positions and makes two same-sized
sequences: `x` contains characters and `y` contains the next character at each
position. For example, if `x` is `abc`, its targets are `bcd`. The model
produces a score (logit) for every possible next character at each position.
Cross-entropy loss measures how well those scores predict the targets;
backpropagation and the optimizer update the model parameters to reduce that
loss.

Every `eval_interval` training steps, the program averages the loss over
`eval_iters` batches from both the training and validation splits. It uses the
same batches every time, so changes in the numbers come from the model rather
than from which text was sampled. This is a measurement only: evaluation does
not update the model, and its time is not counted in the reported training
time. The program also
logs character-level perplexity, calculated as `exp(loss)`. Validation loss
and perplexity are useful for comparing models on data that was not used for
their parameter updates.

For attention models, `block_size` is both the number of characters in each
training sequence and the maximum context considered during generation.
`n_embd` is the width of each character/position representation. Multi-head
attention divides that width among `n_head` heads, so `n_embd` must be
divisible by `n_head`. The bigram model does not use position embeddings or
attention, so `n_embd` and `n_head` do not affect it.

The repository's `LICENSE` file covers the project code. Any external corpus
you use may have separate terms or attribution requirements; check the
license provided by its source.
