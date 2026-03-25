# IITJ-NLP-Assignments

## 📌 Overview

This repository contains solutions for two NLP assignments:

### 🔹 Problem 1: Word2Vec on IITJ Corpus

* Web scraping of IITJ website
* Text preprocessing and corpus creation
* Training **CBOW** and **Skip-Gram (Negative Sampling)** models using PyTorch
* Semantic evaluation (nearest neighbors, analogies)
* Visualization using PCA and word cloud

---

### 🔹 Problem 2: Name Generation using RNNs

* Character-level name generation
* Implemented:

  * Vanilla RNN
* Generates new names from learned patterns

---

## 🔗 GitHub Repository

👉 https://github.com/Chiragkr28/NLU-Assignment-2

---

## 📂 Repository Structure

```
IITJ-NLP-Assignments/
│
├── README.md
├── requirements.txt
│
├── Problem_1_Word2Vec/
│   ├── train_word2vec.py
│   ├── draw_wordcloud.py
│   ├── cleaned_corpus_file.txt
│   ├── Cbow_cluster.png
│   ├── SkipGram_cluster.png
│   └── wordcloud.png
│
└── Problem_2_Name_Generation/
    ├── name_generator_rnn.py
    └── TrainingNames.txt
```

---

## ⚙️ Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/Chiragkr28/NLU-Assignment-2.git
cd NLU-Assignment-2
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

---

### 🔹 Problem 1: Word2Vec Pipeline

Run:

```bash
python Problem_1_Word2Vec/train_word2vec.py
```

### 🔄 What this script does:

* Crawls IITJ website
* Cleans and preprocesses text
* Builds corpus (`cleaned_corpus_file.txt`)
* Trains:

  * CBOW
  * Skip-Gram (Negative Sampling)
* Outputs:

  * Corpus size
  * Top-10 frequent words
  * 300-dimensional embeddings
  * Nearest neighbors
  * Analogy results
* Generates visualizations:

  * `Cbow_cluster.png`
  * `SkipGram_cluster.png`

---

### 🔹 Word Cloud

Run:

```bash
python Problem_1_Word2Vec/draw_wordcloud.py
```

Output:

* `wordcloud.png`

---

### 🔹 Problem 2: Name Generation

Run:

```bash
python Problem_2_Name_Generation/name_generator_rnn.py
```

### 🔄 What this script does:

* Loads dataset (`TrainingNames.txt`)
* Trains a character-level RNN model
* Generates new names
* Prints generated samples in console

---

## 📊 Outputs

### Problem 1:

* `cleaned_corpus_file.txt` → processed dataset
* `Cbow_cluster.png` → CBOW embeddings visualization
* `SkipGram_cluster.png` → Skip-Gram embeddings visualization
* `wordcloud.png` → word frequency visualization

### Problem 2:

* Generated names (printed in console)

---

## ⚠️ Limitations

* **Small dataset size**
  Limited corpus affects embedding quality and generalization.

* **Noisy web data**
  Scraped content may include irrelevant or imperfect text.

* **Limited context understanding**
  Word2Vec captures local context only and lacks deep semantic modeling.

---

## 📈 Future Improvements

* Use larger datasets (Wikipedia, news corpus)
* Replace Word2Vec with Transformer-based models (BERT)
* Train on GPU for faster performance
* Improve data cleaning and filtering

---

## 🛠️ Technologies Used

* Python
* PyTorch
* NLTK
* BeautifulSoup
* Scikit-learn (PCA)
* Matplotlib
* WordCloud

---

## 👨‍💻 Author

**Chirag Kumar**

---

## 📌 Notes

* Ensure internet connection for web scraping (Problem 1)
* First run may take time due to crawling + training
* Outputs are saved as images and printed in console

---
