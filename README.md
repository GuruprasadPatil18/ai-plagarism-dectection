# 🤖 AI Plagiarism Detector

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/) [![Flask](https://img.shields.io/badge/Flask-2.x-black.svg)](https://flask.palletsprojects.com/) [![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.x-yellow.svg)](https://huggingface.co/docs/transformers/index) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A full-stack Python web application that detects plagiarism between two texts. This tool goes beyond simple word-matching to find both **literal (copy-paste)** and **semantic (paraphrased)** similarities using a dual-engine AI approach.

---

## 📸 Application Preview

![Application Preview](image.png)

---

## ✨ Core Features

* **Dual-Engine Detection:**
    * **Literal Engine:** Uses `scikit-learn`'s TF-IDF vectorization and Cosine Similarity to catch exact copy-paste matches with near-perfect accuracy.
    * **Semantic Engine:** Uses a state-of-the-art Sentence-BERT (SBERT) model from `sentence-transformers` to understand the *meaning* of sentences and identify paraphrased content, even if the words are completely different.
* **Sentence Highlighting:** Provides a clear, color-coded breakdown of the suspicious text, highlighting the *exact* sentences identified as plagiarized.
* **Adjustable Sensitivity:** Lets the user choose between **Low (80%)**, **Medium (75%)**, and **High (65%)** sensitivity. This directly controls the AI's confidence threshold, allowing the user to balance between finding all possible matches and avoiding false positives.
* **Simple Web Interface:** A clean, fast, and user-friendly UI built with Flask and minimal HTML/CSS.

---

## 🛠️ How It Works

This project compares a "source" document and a "suspicious" document using two distinct methods:

### 1. Literal (Copy-Paste) Check

This is a classic, fast, and precise method for finding identical text.
1.  **Pre-process:** Both texts are cleaned by removing punctuation, converting to lowercase, and removing common "stop words" (like 'and', 'the', 'is').
2.  **Vectorize:** The cleaned texts are converted into numerical vectors using **TF-IDF** (Term Frequency-Inverse Document Frequency). This algorithm gives higher scores to words that are important and unique to the document.
3.  **Compare:** The **Cosine Similarity** between the two vectors is calculated. A score of `1.0` means they are identical, while `0.0` means they share no words.

### 2. Semantic (Paraphrasing) Check

This is the "AI" part, designed to catch re-worded ideas.
1.  **Tokenize:** Both texts are split into individual sentences using `nltk`.
2.  **Embed:** Each sentence is fed into the **`all-MiniLM-L6-v2` (SBERT)** model. This powerful AI model converts each sentence into a high-dimensional vector (an "embedding") that captures its semantic meaning.
3.  **Compare:** The AI compares the vector of each "suspicious" sentence against all "source" sentences. It finds the *best possible match* for each one.
4.  **Highlight:** If the similarity score for the best match is **above the user-selected threshold** (e.g., 0.75 for "Medium"), the sentence is marked as plagiarized and highlighted for the user.

---

## 💻 Tech Stack

* **Backend:** Python 3.9+, Flask
* **AI / NLP:**
    * `sentence-transformers` (for SBERT embeddings)
    * `scikit-learn` (for TF-IDF and Cosine Similarity)
    * `nltk` (for sentence and word tokenization)
* **Frontend:** Standard HTML5, CSS3
* **Environment:** `venv` (Virtual Environment)

---

## 🚀 How to Run This Project Locally

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/ai-plagiarism-detector.git](https://github.com/YOUR_USERNAME/ai-plagiarism-detector.git)
    cd ai-plagiarism-detector
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    # For Mac/Linux
    python3 -m venv venv
    source venv/bin/activate
    
    # For Windows
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **Install the required libraries:**
    (This file `requirements.txt` contains all the libraries needed)
    ```bash
    pip install -r requirements.txt
    ```

4.  **(First Time Only) Download NLTK data:**
    Run this command to open a Python shell and download the necessary `nltk` packages.
    ```bash
    python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
    ```
    *This will download `punkt` (for sentence splitting) and `stopwords` (for text cleaning).*

5.  **Run the Flask application:**
    ```bash
    python app.py
    ```

6.  **Open in your browser:**
    Navigate to `http://127.0.0.1:5000/` to use the application.

---

## 🔮 Future Improvements

* [ ] **Check against a URL:** Allow users to paste a web URL as the "source text."
* [ ] **File Upload:** Support uploading `.txt`, `.pdf`, or `.docx` files instead of just pasting text.
* [ ] **Batch Checking:** Allow a user to check one "suspicious" document against *multiple* source documents at once.
* [ ] **AI-Generated Text Detection:** Integrate a second model to also detect if the *original* parts of the text were written by an AI (like GPT).

---

## 📝 License

© 2025 Guruprasad | All Rights Reserved.
This project is proprietary and not open-source for redistribution.

---

## 👋 Contact

For any questions or feedback, please reach out to Guruprasad Patil(patilguruprasad2004@gmail.com).