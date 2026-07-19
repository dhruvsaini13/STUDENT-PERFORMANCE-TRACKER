# CODTECH INTERNSHIP 2026
# Student Performance Tracker

**Internship Project**  
**Intern ID:** CITS2751

## 📌 Overview
A regression project that predicts a student's **math score** based on their reading score, writing score, and demographic/background factors — using the Students Performance in Exams dataset.

## 📊 Dataset
- Source: [Students Performance in Exams (Kaggle)](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)
- 1,000 student records, 8 columns: gender, race/ethnicity, parental level of education, lunch type, test preparation course, math score, reading score, writing score
- Target: `math score` (continuous value, 0–100)

## 🛠️ Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (Label Encoding, Standard Scaling, Linear Regression)
- Matplotlib, Seaborn (visualizations)

## 🔍 Approach
1. Loaded and inspected the dataset for missing values and score distributions
2. Explored relationships visually — score correlations, effect of test preparation, and parental education on performance
3. Encoded categorical features using Label Encoding
4. Scaled numerical features using StandardScaler
5. Trained a **Linear Regression** model to predict math score
6. Evaluated using MAE, RMSE, and R² Score
7. Analyzed feature importance via model coefficients, and visualized predicted vs actual scores and residuals

## 📈 Results

| Metric | Score |
|---|---|
| MAE | _add value_ |
| RMSE | _add value_ |
| R² Score | _add value_ |

(See notebook for predicted vs actual score plot and residual distribution.)

## 🔑 Key Insight
**Reading score** and **writing score** turned out to be the strongest predictors of math score — students who perform well in one subject tend to perform well across the board, which the model picks up on strongly through these correlated features. Demographic factors like test preparation course completion and parental education level showed a smaller, but still noticeable, positive effect.

## 🚀 How to Run
1. Open `Student_Performance_Tracker.ipynb` in Google Colab
2. Upload your `kaggle.json` API key when prompted
3. Run all cells sequentially

## 📷 Visualizations Included
- Distribution of math, reading, and writing scores
- Correlation heatmap between scores
- Test preparation course vs math score
- Parental education level vs average math score
- Predicted vs actual math score scatter plot
- Residual distribution

## 🙌 Acknowledgements
Dataset sourced via Kaggle, originally compiled for exploratory data analysis and performance prediction exercises.
