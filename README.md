# ML Foundations

I'm using this repo to learn the math behind modern machine learning, starting from the basics.

| Topic             | Notebook                                                                                       | Scope                                                                                                          | Status      | Colab                                                                                                                                                                                                                    |
| ----------------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 01 Python basics  | [01 Hello world and Python arithmetic](01-python-basics/01-hello-world.ipynb)                  | Checks that the notebook runs, then the arithmetic operators, order of operations, and why floats aren't exact | Done        | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/01-python-basics/01-hello-world.ipynb)                     |
| 02 Linear algebra | [01 Vectors and matrices](02-linear-algebra/01-vectors-and-matrices.ipynb)                     | Vectors, the dot product, matrix multiplication, the transpose, and the identity, in NumPy                     | In progress | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/02-linear-algebra/01-vectors-and-matrices.ipynb)           |
| 02 Linear algebra | [02 Linear transformations](02-linear-algebra/02-linear-transformations.ipynb)                 | What a matrix does to a grid, composition, determinants as area, and dot products as similarity                | Not started | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/02-linear-algebra/02-linear-transformations.ipynb)         |
| 02 Linear algebra | [03 Attention from dot products](02-linear-algebra/03-attention-from-dot-products.ipynb)       | Attention weights, scaling, and causal masking, checked against PyTorch                                        | Not started | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/02-linear-algebra/03-attention-from-dot-products.ipynb)    |
| 02 Linear algebra | [04 Least squares and conditioning](02-linear-algebra/04-least-squares-and-conditioning.ipynb) | One fit done three ways, and why gradient descent struggles when features have different scales                | Not started | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/02-linear-algebra/04-least-squares-and-conditioning.ipynb) |
| 02 Linear algebra | [05 SVD, PCA and low-rank updates](02-linear-algebra/05-svd-pca-and-low-rank.ipynb)            | Image compression, finding hidden structure, and the idea behind LoRA                                          | Not started | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/02-linear-algebra/05-svd-pca-and-low-rank.ipynb)           |
| 02 Linear algebra | [06 Probing for velocity](02-linear-algebra/06-probing-for-velocity.ipynb)                     | Reading, removing, and steering a planted direction in a toy model                                             | Not started | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/02-linear-algebra/06-probing-for-velocity.ipynb)           |
| 03 Zero to Hero   | [01 Tensors and autograd](03-zero-to-hero/01-tensors-and-autograd.ipynb)                       | PyTorch tensors and broadcasting, then autograd checked against a gradient I worked out by hand                | Done        | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/03-zero-to-hero/01-tensors-and-autograd.ipynb)             |
| 04 PyTorch        | [01 Training a neural network](04-pytorch/01-training-a-neural-network.ipynb)                  | Dataset, DataLoader, nn.Module, the training loop, learning rates, and saving                                  | Not started | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/04-pytorch/01-training-a-neural-network.ipynb)             |
| 04 PyTorch        | [02 Probing a network I trained](04-pytorch/02-probing-a-network-i-trained.ipynb)              | Predicting where a dot moves next, then testing whether the network represents and uses velocity               | Not started | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/04-pytorch/02-probing-a-network-i-trained.ipynb)           |

## Notes

Reading notes as PDFs, numbered in the order I worked through them and kept here so I can come back to them. The short version is the post [How an LLM gets trained](https://suhai.yehuza.com/projects/how-an-llm-gets-trained) on my site.

| Note                                                                           | What it covers                                                                                                                                                                              |
| ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [01 ML introduction](notes/01-ml-introduction.pdf)                             | My handwritten glossary of about 200 ML terms, regrouped into 16 topics, with corrections marked in blue                                                                                    |
| [02 Neural networks](notes/02-neural-networks.pdf)                             | The [3Blue1Brown neural network series](https://www.3blue1brown.com/topics/neural-networks): what a network is, gradient descent, backpropagation, and transformers                         |
| [03 How LLMs are trained](notes/03-how-llms-are-trained.pdf)                   | Andrej Karpathy's [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI): pre-training, fine-tuning, reinforcement learning, and how the model behaves as a result |
| [04 Backpropagation and attention](notes/04-backpropagation-and-attention.pdf) | Notes from four videos: how backpropagation works, with a tiny network worked out by hand, then attention, self-attention, and how they lead to the transformer                             |

## Target areas

- `01-python-basics/`: a warm-up, to make sure the setup works.
- `02-linear-algebra/`: vectors, matrices, and a statistics refresher.
- `03-zero-to-hero/`: my work through Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html).
- `04-pytorch/`: the PyTorch workflow, from loading data to looking inside a trained network.

## Running the notebooks

I work in VS Code and push to GitHub. Any notebook can also be opened and run in Google Colab.

### Locally, in VS Code

You need [uv](https://docs.astral.sh/uv/). It reads the Python version (3.13) from `.python-version` and the exact package versions from `uv.lock`.

```bash
uv sync
```

Then open a notebook in VS Code with the Python and Jupyter extensions, and pick the `.venv` kernel.

### In Colab

- **From VS Code:** with the Colab extension, choose **Select Kernel > Colab > New Colab Server**. The notebook stays in the repo, and only the kernel runs on Colab.
- **From GitHub:** click the notebook's badge in the table above.

## License

MIT © 2026 Suhai Yehuza
