# AI Practical Viva Prep

Exam focus: tomorrow's viva/practical is based on the 10 practicals in the lab manual PDF. The folder code has been adjusted to run locally instead of depending on Colab paths.

## How To Run Quickly

Use these from the main folder:

```powershell
py "Practical NO 01\dsbda_assignemntno_01.py"
py "Practical NO 02\dsbda_assignment02.py"
py "Practical NO 03\dsbda_assignmentno3.py"
py "Practical No 04\dsbda_assignmentno04.py"
py "Practical No 05\dsbda_assignmentno5.py"
py "Practical NO 06\dsbda_assignmentno6.py"
py "Practical no 07\practical_no_07_.py"
py "Practical No 08\practical_no_08.py"
py "Practical No 09\practical_no_09.py"
py "Practical No 10\practical_no_10.py"
```

For practicals 8, 9, and 10, plots are saved in each practical's `plots` folder.

## 5-Minute Viva Formula

For any practical, answer in this order:

1. Aim: what the practical does.
2. Dataset: what rows/features/target are used.
3. Preprocessing: missing values, encoding, scaling, outliers, or cleaning.
4. Method: algorithm or plot used.
5. Output: metric, graph, or inference.

Use this as a quick revision sheet before the practical/viva. The manual has 10 experiments, and the code folders now follow the same sequence.

## Practical 1: Data Wrangling I

Aim: Load an open-source dataset, inspect it, handle data types, normalize numeric values, and convert categorical variables to numeric form.

Key points:
- Data wrangling means collecting, cleaning, formatting, and transforming raw data into usable form.
- `isnull().sum()` checks missing values.
- `describe()` gives count, mean, standard deviation, min, quartiles, and max for numeric columns.
- `df.info()` shows non-null counts and data types.
- Normalization scales values to a common range, usually 0 to 1.
- Categorical-to-numeric conversion is needed because many ML algorithms work with numbers.

Formula:
```text
Min-Max normalization = (x - min) / (max - min)
```

Likely viva questions:
- What is data wrangling?
- Why do we normalize data?
- Difference between categorical and numerical data?
- What does `describe()` show?
- Why convert categorical variables?

## Practical 2: Data Wrangling II

Aim: Create an academic performance dataset, treat missing values and outliers, and apply transformations.

Key points:
- Missing numeric values can be filled using mean or median.
- Missing categorical values can be filled using mode.
- Outliers are unusual values far from normal observations.
- IQR method is commonly used for outlier detection.
- Transformation changes scale or shape of data distribution.

Formula:
```text
IQR = Q3 - Q1
Lower limit = Q1 - 1.5 * IQR
Upper limit = Q3 + 1.5 * IQR
```

Likely viva questions:
- What is an outlier?
- Why use median for skewed data?
- What is IQR?
- Difference between normalization and standardization?
- Why apply log transformation?

## Practical 3: Descriptive Statistics

Aim: Calculate summary statistics and grouped statistics, then show species-wise Iris statistics.

Key points:
- Mean is average.
- Median is middle value after sorting.
- Mode is most frequent value.
- Standard deviation measures spread around the mean.
- Grouping helps compare numeric variables category-wise.

Likely viva questions:
- Define mean, median, mode.
- What does standard deviation tell us?
- Why use `groupby()`?
- What are percentiles?
- Why is Iris dataset popular?

## Practical 4: Linear Regression

Aim: Build a linear regression model to predict house prices.

Key points:
- Linear regression predicts a continuous value.
- Independent variables are features.
- Dependent variable is the target.
- Model equation is `y = mx + c` for simple regression.
- MSE measures average squared prediction error.
- R2 tells how much variance is explained by the model.

Likely viva questions:
- What is linear regression?
- Difference between simple and multiple linear regression?
- What is MSE?
- What is R2 score?
- Why split train and test data?

## Practical 5: Logistic Regression

Aim: Classify whether a user purchased a product using Age and EstimatedSalary.

Key points:
- Logistic regression is used for classification.
- It predicts probability using the sigmoid function.
- Confusion matrix gives TP, TN, FP, FN.
- Accuracy = correct predictions / total predictions.
- Precision focuses on correctness of positive predictions.
- Recall focuses on how many actual positives were found.

Likely viva questions:
- Why is logistic regression used for classification?
- What is sigmoid function?
- Explain TP, TN, FP, FN.
- Difference between precision and recall?
- What is error rate?

## Practical 6: Naive Bayes

Aim: Classify Iris flowers using Gaussian Naive Bayes.

Key points:
- Naive Bayes is based on Bayes theorem.
- It assumes features are independent.
- GaussianNB is used for continuous numeric features.
- Iris classification has three classes: setosa, versicolor, virginica.

Formula:
```text
P(A|B) = P(B|A) * P(A) / P(B)
```

Likely viva questions:
- State Bayes theorem.
- Why is it called naive?
- Types of Naive Bayes?
- Why use GaussianNB for Iris?
- What is prior and posterior probability?

## Practical 7: Text Analytics

Aim: Apply tokenization, POS tagging, stop word removal, stemming, lemmatization, and TF-IDF.

Key points:
- Tokenization breaks text into words or sentences.
- POS tagging identifies grammar roles like noun, verb, adjective.
- Stop words are common words like "is", "the", "and".
- Stemming cuts words to root form, sometimes roughly.
- Lemmatization returns meaningful dictionary form.
- TF-IDF converts text into numerical features.

Likely viva questions:
- Difference between stemming and lemmatization?
- What are stop words?
- What is POS tagging?
- What is TF-IDF?
- Why preprocess text before ML?

## Practical 8: Titanic Visualization

Aim: Use Seaborn to visualize patterns in Titanic data.

Key points:
- Titanic dataset has passenger survival, class, gender, age, fare, etc.
- Countplot shows category frequency.
- Barplot can show average survival rate.
- Jointplot shows relationship between two numeric columns.
- Pairplot compares multiple numeric variables at once.

Likely viva questions:
- Why use data visualization?
- What is Seaborn?
- Difference between countplot and barplot?
- What patterns can be seen in Titanic data?
- Why use hue?

## Practical 9: Titanic Boxplot

Aim: Plot age distribution by gender and survival status.

Key points:
- Boxplot shows median, quartiles, spread, and outliers.
- `sex` is on x-axis, `age` is on y-axis.
- `hue='survived'` separates survived and not survived groups.
- Missing age values are dropped for clean boxplot.

Likely viva questions:
- What does a boxplot show?
- What is median in a boxplot?
- How are outliers shown in boxplot?
- Why drop missing age values?
- What is the purpose of `hue`?

## Practical 10: Iris Visualization

Aim: List Iris features, plot histograms and boxplots, compare distributions, and identify outliers.

Key points:
- Iris features: sepal_length, sepal_width, petal_length, petal_width, species.
- Histogram shows distribution of one numeric feature.
- KDE line estimates smooth distribution.
- Boxplot helps detect outliers.
- IQR rule can count outliers.

Likely viva questions:
- Name the four Iris numeric features.
- Difference between histogram and boxplot?
- What is KDE?
- Which plot is best for outlier detection?
- What does species represent?

## Last-Minute Practical Strategy

1. First explain the aim in one clear sentence.
2. Then explain the dataset and target variable.
3. Mention preprocessing steps.
4. Explain the model or visualization.
5. End with metrics or inference.

Short answer pattern:
```text
In this practical, I loaded the dataset, checked missing values and data types, performed preprocessing, applied the required algorithm/plot, and interpreted the output using metrics or visual inference.
```
