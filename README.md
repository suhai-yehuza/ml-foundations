# ML Foundations

I'm using this repo to learn the math behind modern machine learning, starting from the basics, so my foundations are solid before I rely on libraries to build things.

## How I'm learning

I write most of the code myself first: I run it, fix it, and commit it. Then I refine it with Claude. So most changes come in pairs of commits:

- `pre-ai-<topic>`: my own attempt. Expect mistakes.
- `post-ai-<topic>`: the same work after review, with those mistakes fixed.

Comparing a pair shows what I got wrong and what I learned from it.

## Notebooks

The notebooks build on each other, so go in order. Folders are numbered in the order to work through them, and so are the notebooks inside each folder. Each one starts small and grows as I learn.

| Topic | Notebook | Scope | Colab |
| ----- | -------- | ----- | ----- |
| 01 Python basics | [01 Hello world and Python arithmetic](01-python-basics/01-hello-world.ipynb) | Checks that the notebook runs, then the arithmetic operators, order of operations, and why floats aren't exact | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/01-python-basics/01-hello-world.ipynb) |
| 02 Linear algebra | [01 Vectors and matrices](02-linear-algebra/01-vectors-and-matrices.ipynb) | Vectors, the dot product, matrix multiplication, the transpose, and the identity, in NumPy | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/02-linear-algebra/01-vectors-and-matrices.ipynb) |
| 03 Zero to Hero | [01 Tensors and autograd](03-zero-to-hero/01-tensors-and-autograd.ipynb) | PyTorch tensors and broadcasting, then autograd checked against a gradient I worked out by hand | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhai-yehuza/ml-foundations/blob/master/03-zero-to-hero/01-tensors-and-autograd.ipynb) |

## Notes

Reading notes as PDFs, numbered in the order I worked through them and kept here so I can come back to them. The short version is the post [How an LLM gets trained](https://suhai.yehuza.com/projects/how-an-llm-gets-trained) on my site.

| Note | What it covers |
| ---- | -------------- |
| [01 ML introduction](notes/01-ml-introduction.pdf) | My handwritten glossary of about 200 ML terms, regrouped into 16 topics, with corrections marked in blue |
| [02 Neural networks](notes/02-neural-networks.pdf) | The [3Blue1Brown neural network series](https://www.3blue1brown.com/topics/neural-networks): what a network is, gradient descent, backpropagation, and transformers |
| [03 How LLMs are trained](notes/03-how-llms-are-trained.pdf) | Andrej Karpathy's [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI): pre-training, fine-tuning, reinforcement learning, and how the model behaves as a result |

## Target areas

- `01-python-basics/`: a warm-up, to make sure the setup works.
- `02-linear-algebra/`: vectors, matrices, and a statistics refresher.
- `03-zero-to-hero/`: my work through Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html).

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
