# Jigsaw - Agile Community Rules Classification

**Course:** CENG313  
**Group:** 33

This repository contains our group's work for the **Jigsaw - Agile Community Rules Classification** Kaggle competition as part of the CENG313 course assignments.

## Team Members
*   **Member 1:** Ayşe Sena Nasır | Student ID: 23118080083 | GitHub: senanasir
*   **Member 2:** Ecem Uçlusoy | Student ID: 23118080067 | GitHub: Ecem6

---

## 1. Project Overview & Kaggle Competition
The goal of this project is to build a binary classifier that predicts whether a Reddit comment broke a specific subreddit rule. Unlike standard toxic comment classification, this task requires a context-aware approach, as community norms and specific rules vary heavily across different subreddits. 
* **Competition Link:** [Jigsaw - Agile Community Rules Classification](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/overview)

## 2. Dataset
The dataset consists of a small labeled set (`train.csv` - ~2029 records) and a larger unlabeled test set. 
*   **Key Features:** `body` (the text of the comment), `rule` (the text of the rule being evaluated), `subreddit` (the community) and `positive_example_1/2`, `negative_example_1/2` (example comments that do / do not violate the rule).
*   **Target Variable:** `rule_violation` (0: No violation, 1: Violation).
*   **Characteristics:** The dataset is noisy (contains URLs, markdown, newlines) and has an imbalanced class distribution, necessitating rigorous text preprocessing and class-weighting strategies.

## 3. Our Approach
We follow a structured, modular pipeline divided into two main assignments:

**Assignment 1: EDA and Baseline Implementation**
*   **Data Cleaning:** Lowercased the text and used regex to remove URLs, punctuation and extra whitespace.
*   **Feature Engineering:** Concatenated the `clean_rule` and `clean_body` columns to create a context-aware textual feature (`combined_text`).
*   **Vectorization:** TF-IDF Vectorizer with `max_features=5000`.
*   **Baseline Model:** Logistic Regression (`max_iter=1000`), evaluated with ROC-AUC on a stratified 80/20 train/validation split.
**Assignment 2: Proposed Solution**
*   **Data Augmentation:** The positive/negative example comments of every row (from both `train.csv` and `test.csv`) are converted into labelled training rows (positive → 1, negative → 0). This gives labelled data for every rule in the test set, including rules unseen in `train.csv`. Duplicate (rule, comment) pairs are merged by majority label, and validation comments are removed from the training pool to prevent leakage.
*   **Model:** Fine-tuned **RoBERTa-base** cross-encoder that reads the rule and the comment together as a sentence pair (max length 256, lr 2e-5, batch size 16, 3 epochs, fp16).
*   **No destructive cleaning:** Raw text (including URLs) is passed to the tokenizer.

## 4. Results
| Model | Validation ROC-AUC | Kaggle Public | Kaggle Private |
| :--- | :---: | :---: | :---: |
| **Assignment 1:** TF-IDF + Logistic Regression | 0.8283 | 0.55470 | 0.57485 |
| **Assignment 2:** RoBERTa-base + rule-example augmentation | 0.85772 | 0.89420 | 0.89002 |

The baseline's high validation score did not transfer to Kaggle because the test set contains rules that are not in `train.csv`. Using the rule examples as training data solved this problem.

## 5. Repository Structure
Following the CENG313 guidelines, reusable codes are modularized inside the `src/` directory.
```
GROUP33_CENG313/
├── assignment1_eda_baseline.ipynb   # Assignment 1: EDA + baseline (Colab)
├── assignment2_solution.ipynb       # Assignment 2: proposed solution (Colab, GPU)
├── src/
│   ├── data.py      # load_data, clean_text, preprocess_and_vectorize
│   ├── models.py    # train_baseline_model, evaluate_model
│   └── utils.py     # plot_target_balance, save_submission
├── data/            # place train.csv / test.csv here for local runs
├── submissions/     # Kaggle submission screenshots
└── requirements.txt
```

## 6. How to Run the Notebooks

### Local Execution
1. **Clone the repository:** Run `git clone https://github.com/ceng313-2026/GROUP33_CENG313.git` and navigate into the project folder.
2. **Environment setup:** Create a virtual environment using your preferred method (e.g., `python -m venv venv`) and activate it.
3. **Install dependencies:** Execute `pip install -r requirements.txt` to install required libraries like `pandas`, `scikit-learn`, and `matplotlib`.
4. **Data preparation:** Accept the competition rules on Kaggle and download the dataset. Extract the files and place them in a dedicated `data/` folder at the root of the project (ensuring paths like `data/train.csv` and `data/test.csv` are valid).
5. **Run the code:** Open `assignment1_eda_baseline.ipynb` in Jupyter Notebook/Lab, ensure your virtual environment is selected as the kernel, and execute the cells sequentially.

### Google Colab Execution
To run the project in the cloud without local setup, you can pull the repository directly into a Colab instance.
1. Open the notebook in Google Colab using the **"Open in Colab"** badge at the top of each notebook.
2. For Assignment 2, select a GPU: `Runtime > Change runtime type > T4 GPU`.
3. Upload `train.csv` and `test.csv` to `/content` (Files panel on the left).
4. Run all cells (`Runtime > Run all`). The first cell fetches the source code and changes the working directory:
   ```python
   %cd /content
   !rm -rf GROUP33_CENG313
   !git clone https://github.com/ceng313-2026/GROUP33_CENG313.git
   %cd GROUP33_CENG313
   ```
5. The Assignment 2 notebook saves and downloads `submission.csv`.

## 7. Progress Log
| Period | Work Done |
| :--- | :--- |
| Week 1 of November | Repository setup, EDA of `train.csv`, text cleaning, TF-IDF + Logistic Regression baseline (Assignment 1). |
| Week 2 of November | First Kaggle submission (public 0.55470). Analysis showed that the test set contains rules unseen in `train.csv`. |
| Week 3 of December | Experiments with improved TF-IDF features and LightGBM; switched to rule-example augmentation and a fine-tuned RoBERTa-base model. |
| Week 4 of December | Final Assignment 2 notebook on Google Colab, Kaggle submission (public 0.89420), README update. |

## 8. Kaggle Submission History
| Submission Phase | Public Score (ROC-AUC) | Private Score (ROC-AUC) | Model / Approach Description |
| :--- | :---: | :---: | :--- |
| **Submission 1** | **0.55470** | **0.57485** | Baseline TF-IDF + Logistic Regression |
| **Submission 2** | **0.89420** | **0.89002** | RoBERTa-base + rule-example augmentation |
