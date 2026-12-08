# Python & AI Projects

Four applied machine-learning projects, each trained, evaluated and documented — including where the model fails.

This repo is the **applied** half of my learning. The theory half lives in [The-first-principle](https://github.com/iam-dev-Adarsh/The-first-prinicple) (algorithms built from scratch) and [deep-ml](https://github.com/iam-dev-Adarsh/deep-ml) (practice problems).

---

## Projects

| # | Project | Paradigm | Stack | Measured result |
| :-: | --- | --- | --- | --- |
| 0 | [**Shakespeare Text Generator**](0.RRN_text_generator) | Character-level sequence modelling | TensorFlow, Keras, NumPy | Stacked 128-unit LSTM on ~1.1M chars (500k subset); temperature 0.2 → 0.8 trades structure for invention |
| 1 | [**NEAT Self-Driving Car**](1.Self_driving_AI_game) | Neuroevolution / genetic algorithms | neat-python, Pygame | Best fitness **2,604 → 6,245** in four generations; no labels, no backpropagation |
| 2 | [**Fake or Real News Classifier**](2.Fake_or_Truth) | Classical NLP classification | scikit-learn, TF-IDF, LinearSVC | TF-IDF + LinearSVC baseline with its limits documented |
| 3 | [**CIFAR-10 Image Classifier**](3.IMG_Classifier_TFandCNN) | Convolutional computer vision | TensorFlow, Keras, OpenCV | **63.32%** test accuracy over 20 epochs; top-3 confidence at inference (e.g. car 99.33%) |

Every folder contains a `README.md` (design + architecture), `main.py` or `main.ipynb` (the implementation) and `OUTPUT.md` (a real captured run).

---

## Repository layout

```
python-ai-projects/
├── 0.RRN_text_generator/       # Char-level LSTM: bench → train → sample
├── 1.Self_driving_AI_game/     # NEAT cars, 5-ray raycasting, Pygame
├── 2.Fake_or_Truth/            # TF-IDF + LinearSVC notebook
└── 3.IMG_Classifier_TFandCNN/  # CNN on CIFAR-10 + OpenCV inference
```

Each project is self-contained: its own README, entry point and output log. No shared package to install.

---

## Running a project

Requires **Python 3.10+** (3.12 tested).

```bash
git clone https://github.com/iam-dev-Adarsh/python-ai-projects.git
cd python-ai-projects

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install tensorflow keras numpy pandas scikit-learn opencv-python neat-python pygame
```

Then, from inside any project folder:

```bash
cd 3.IMG_Classifier_TFandCNN
python main.py
```

The notebook project is opened directly:

```bash
jupyter notebook 2.Fake_or_Truth/main.ipynb
```

---

## What each project taught me

**LSTM text generation** — that a language model is just next-character prediction at scale, and that *temperature* is a dial between grammar and imagination. At 0.2 the model produces correct meter but safe phrasing; at 0.8 it invents words. Coherence is a choice, not a property.

**NEAT self-driving** — that learning does not require gradients. Fitness, speciation and mutation discovered steering policies from nothing. Getting it to run on Python 3.12 meant reading the library's schema instead of copying a tutorial's config.

**Fake or real news** — that a 95%+ accuracy headline means nothing without knowing the dataset. This model learns the *writing style* of a corpus, not whether a claim is true, and the README says so.

**CIFAR-10 CNN** — that 63% is honest progress, not a result. Twenty epochs on 10 classes is a starting point; the next gains come from augmentation and regularisation, not a bigger network.

---

## Roadmap

- [ ] Data augmentation + regularisation to push CIFAR-10 past 75%
- [ ] Attention from scratch, then a small transformer language model
- [ ] Embeddings + a RAG pipeline over a real document set
- [ ] An agentic tool-use demo
- [ ] Reproducible training scripts with fixed seeds and saved metrics

---

## Related

- [The-first-principle](https://github.com/iam-dev-Adarsh/The-first-prinicple) — 12 ML algorithms rebuilt from their maths
- [deep-ml](https://github.com/iam-dev-Adarsh/deep-ml) — 30 practice problems solved by hand
- [My portfolio](https://github.com/iam-dev-Adarsh) — the short version

---

**Don't just use the model. Understand how it came to be.**

Questions or suggestions → [iamvoid03@gmail.com](mailto:iamvoid03@gmail.com)
