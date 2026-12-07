# Text Mining British Airways Customer Reviews

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/petrovskasara16/Text-Mining-British-Airways-Customer-Reviews/blob/main/OMIS_683_Final_Project_Petrovska.ipynb)

**What separates British Airways passengers who recommend the airline from those who don't?**
This project uses exploratory analysis, NLP, and machine learning on 3,500+ customer reviews to answer that question, and builds a classifier that predicts whether a passenger will recommend BA from their review text alone.

*Final project for MSDA/OMIS 683 at Northern Illinois University.*

---

## Key Findings

- **Ratings are falling.** The average review rating dropped from **5.92 in 2014 to 3.16 in 2023**, the lowest year in the data. 60% of passengers do not recommend BA.
- **Value for money drives recommendations.** Of six service areas, value for money had the strongest correlation with recommending (**0.80**), followed by food & beverages (0.70). Entertainment had the weakest (0.51).
- **Seat class and traveller type matter.** 49% of First Class passengers recommend BA vs. 36% in Economy. Business travellers are the least satisfied group (22% recommend).
- **Unhappy reviews are about how problems were handled.** Words like *told*, *customer*, and *cancelled* appear about **6x more often** per review in not-recommended reviews, pointing to delays, lost luggage, and customer service, not just the in-flight experience.
- **Adjectives separate the groups clearly.** *Excellent*, *comfortable*, and *friendly* are 3–5x more common in recommended reviews; *worst* and *poor* dominate the negative ones.
- **Sentiment tracks ratings.** TextBlob sentiment rises steadily from -0.03 (1-star) to 0.30 (10-star).
- **Best model: balanced Logistic Regression, 83% accuracy.** It correctly identifies 77% of "recommend" reviews, compared with only 22% for Naive Bayes.

## Model Comparison

| Model | Accuracy | "Yes" Recall | "No" Recall | Weighted F1 |
| --- | --- | --- | --- | --- |
| Naive Bayes | 0.68 | 0.22 | 0.98 | 0.62 |
| Logistic Regression | 0.81 | 0.63 | 0.92 | 0.80 |
| **Logistic Regression (balanced)** | **0.83** | **0.77** | 0.86 | **0.83** |

Because 60% of reviews are "no", Naive Bayes mostly predicted "no" and barely beat the 61% baseline. Using `class_weight='balanced'` fixed this. Testing on new, unseen reviews showed all models handle clear cases well, but none can detect sarcasm, since they rely on word counts.

## Methods

1. **Data cleaning:** dropped unused columns, treated `-1` service ratings as missing, parsed dates, handled missing values, and removed 59 duplicate reviews (3,616 → 3,555 reviews).
2. **Exploratory analysis:** recommendation rates, rating distribution, ratings over time, breakdowns by seat class and traveller type, service-area averages, and correlations with recommending.
3. **Text preprocessing:** lowercasing, punctuation and number removal, and stopword removal with a custom list (airline-specific words added; negations like *not*/*no* kept for classification).
4. **Word frequency and word clouds:** compared recommended vs. not recommended reviews, normalized per 100 reviews to account for the uneven group sizes.
5. **Adjective extraction (spaCy):** part-of-speech tagging to find the descriptive words each group uses.
6. **Sentiment analysis (TextBlob):** polarity scores compared against ratings and recommendations.
7. **Document classification:** TF-IDF (unigrams + bigrams), 80/20 train-test split, and Naive Bayes vs. Logistic Regression vs. balanced Logistic Regression.

## Tools

Python · pandas · NumPy · Matplotlib · seaborn · NLTK · spaCy · TextBlob · WordCloud · scikit-learn · Google Colab

## Data

[British Airline Review Dataset](https://www.kaggle.com/datasets/dharun4772/british-airline-review-dataset/data) (Kaggle): 3,616 reviews from 2012–2023 with overall ratings, service-area ratings, seat class, traveller type, and a recommended (yes/no) label.

The dataset is not included in this repo. Download it from Kaggle to run the notebook.

## How to Run

1. Click the **Open in Colab** badge above.
2. Download `airline_review.csv` from Kaggle and upload it to your Google Drive.
3. Update the file path in the "Load the Data" cell to match your Drive location.
4. Run all cells.

---

**Sara Petrovska** · M.S. Business Analytics & AI, Northern Illinois University
