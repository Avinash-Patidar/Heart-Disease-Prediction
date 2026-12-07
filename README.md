# Heart Disease Prediction Using Logistic Regression

A Machine Learning project that uses **Logistic Regression** to predict the 10-year risk of Coronary Heart Disease(CHD) based on patient health parameters.

## Project Overview

Heart disease is one of the major health concerns worldwide. Early identification of potential risk factors can help people understand the importance of preventive healthcare.

This project uses the **Framingham Heart Disease Dataset** and a supervised Machine Learning algorithm called **Logistic Regression** to predict whether a patient is likely to develop Coronary Heart Disease(CHD) within the next 10 years.

The project also provides an interactive user-input feature that allows users to enter patient health information and receive a model prediction along with its estimated probability.

---

## Project Objectives

- Analyze and preprocess the Framingham Heart Disease Dataset.
- Handle missing values and prepare the dataset for Machine Learning.
- Perform Exploratory Data Analysis(EDA) using data visualization.
- Train a Logistic Regression classification model.
- Evaluate model performance using accuracy, classification report, and confusion matrix.
- Predict heart disease outcomes using new, unseen patient data/information.

---

## Live Prediction Demo

```text
----- Predict Heart Disease for New Patient Information -----
Enter Age: 61
Enter Sex (1 = Male, 0 = Female): 0
Enter Cigarettes per Day: 20
Enter Total Cholesterol: 200
Enter Systolic BP: 100
Enter Glucose Level: 103

GIF successfully generated!
File: Demo.gif

Prediction (0 = No Heart Disease, 1 = Heart Disease):  0
Probability of Heart Disease: 14.06 %
```
![Heart Disease Prediction Demo](Heart_Disease_Prediction_Demo/Patient_One_Demo.gif)

```text
----- Predict Heart Disease for New Patient Information -----
Enter Age: 75
Enter Sex (1 = Male, 0 = Female): 1
Enter Cigarettes per Day: 30
Enter Total Cholesterol: 225
Enter Systolic BP: 100
Enter Glucose Level: 103

GIF successfully generated!
File: Demo.gif

Prediction (0 = No Heart Disease, 1 = Heart Disease):  1
Probability of Heart Disease: 50.79 %
```
![Heart Disease Prediction Demo](Heart_Disease_Prediction_Demo/Patient_Two_Demo.gif)

Note: This GIF demonstrates the input and prediction workflow visually. The actual model prediction is calculated before the animation starts; the animation then presents those results as if they are appearing live. Also, the predicted probability is an educational model output, not a clinically validated personal risk estimate.

---

## Technologies & Libraries Used

| Technology   | Purpose                                 |
|--------------|-----------------------------------------|
| Python       | Programming language                    |
| NumPy        | Numerical operations and arrays         |
| Pandas       | Dataset loading and manipulation        |
| Scikit-learn | Data preprocessing and Machine Learning |
| Matplotlib   | Data visualization                      |
| Seaborn      | Statistical visualization               |
| Google Colab | Development and execution environment   |

---

## Dataset Information

The project uses the **Framingham Heart Disease Dataset**, originally downloaded from Kaggle.

**Original Dataset:**
- File name: `framingham.csv`
- Total records: 4240
- Total columns: 16

The dataset contains patient health information and the target variable `TenYearCHD`.

**Data Preparation:**
1. Removed the unnecessary `education` column.
2. Renamed `male` to `Sex_male`.
3. Removed rows containing missing values using Pandas `dropna()`.

After preprocessing(removing unnecessary columns and missing-value rows), the prepared dataset contains **3751 records and 15 columns**.

### Selected Input Features

The project uses the following six features for prediction:

| Feature      | Description                         |
|--------------|-------------------------------------|
| `age`        | Age of the patient                  |
| `Sex_male`   | Gender (1 = Male, 0 = Female)       |
| `cigsPerDay` | Number of cigarettes smoked per day |
| `totChol`    | Total cholesterol level             |
| `sysBP`      | Systolic blood pressure             |
| `glucose`    | Glucose level                       |

### Target Variable

`TenYearCHD` represents the 10-year Coronary Heart Disease outcome.
- `0` - No CHD within 10 years.
- `1` - CHD within 10 years.

---

## Project Structure

```text
Heart-Disease-Prediction/
│
├── Notebook/
│         └──Heart_Disease_Prediction.ipynb
|
├── Heart_Disease_Prediction_Dataset/
│                              └── framingham.csv
│
├── Heart_Disease_Prediction_Demo/
|                              ├── Patient_One_Demo.gif       
│                              └── Patient_Two_Demo.gif
|
├── Snapshots/
|           ├── Screenshot124600.png
|           ├── Screenshot130423.png
|           ├── Screenshot130443.png
|           ├── Screenshot165113.png
|           └── Screenshot165206.png
|
└── README.md
```
---

## Project Workflow

The project is implemented in eight main steps.

### Step 1: Importing Necessary Libraries

Import NumPy, Pandas, Scikit-learn preprocessing, Matplotlib, and Seaborn for data handling, preprocessing, and visualization.

### Step 2: Mount Google Drive

Connect Google Drive with Google Colab to access the dataset and project files.

### Step 3: Data Preparation

- Load the Framingham dataset using Pandas.
- Remove the unnecessary `education` column.
- Rename `male` to `Sex_male`.
- Remove rows containing missing values using `dropna()`.
- Check the distribution of the target variable using `value_counts()`.

**Target distribution:**

| CHD Class  | Number of Patients |
|------------|--------------------|
| 0 - No CHD | 3179               |
| 1 - CHD    | 572                |
| **Total**  | **3751**           |

### Step 4: Splitting the Dataset

- Select six important input features and the target variable.
- Standardize the input features using `StandardScaler`.
- Split the dataset into training and testing sets.

**Dataset split:**

- Training data: 70% (2625 records)
- Testing data: 30% (1126 records)

### Step 5: Exploratory Data Analysis(EDA)

Perform data visualization to understand the distribution of heart disease cases.

- **Step 5.1:** Visualize the 10-year CHD distribution using a Seaborn count plot.
- **Step 5.2:** Plot individual patient CHD status using Pandas plotting.

![Class Distribution](Snapshots/Screenshot165206.png)

### Step 6: Fitting Logistic Regression Model

Create and train the Logistic Regression model using the training dataset.

The model learns patterns between the selected patient health features and the target variable.

### Step 7: Evaluating Logistic Regression Model

- Generate predictions on the test dataset.
- Calculate model accuracy using `accuracy_score()`.
- Evaluate model performance using a classification report.
- Visualize the confusion matrix using a Seaborn heatmap.

![Confusion Matrix](Snapshots/Screenshot165113.png)

### Step 8: Model Predictions on Unseen Data

Allow users to enter new patient information:

- Age
- Sex
- Cigarettes per day
- Total cholesterol
- Systolic blood pressure
- Glucose level

The same feature scaling is applied before passing the new data to the trained model.

The model generates:
- Predicted CHD class (0 or 1).
- Estimated probability of class 1 (CHD).

---

## Model Architecture

Our project uses **Logistic Regression**, a supervised Machine Learning algorithm provided by the Scikit-learn library, to perform binary classification and predict the 10-year risk of Coronary Heart Disease (CHD).

### 1. Logistic Regression Algorithm

Logistic Regression is a supervised machine learning algorithm used for classification problems. 

Unlike linear regression, which predicts continuous values it predicts the probability that an input belongs to a specific class.
![Logistic Regression vs Linear Regression](Snapshots/Screenshot130423.png)

It is a Linear Classifier Algorithm.

It is used for binary classification where the output can be one of two possible categories such as Yes/No, True/False or 0/1.
![Logistic Regression Types](Snapshots/Screenshot130443.png)

It uses the **Sigmoid Activation Function** to convert the model's calculated value into a probability between 0 and 1.

### 2. Model Training Approach

- We initialize a new Logistic Regression model using `LogisticRegression()`.
- The model is trained from scratch using the Framingham Heart Disease Dataset.
- During training, the model learns the coefficients and patterns from the selected input features using `fit()`.
- We use the trained model to make predictions on unseen testing data and new patient information.

**Note:** We implemented Logistic Regression using Scikit-learn. We initialized a new model and trained it on the Framingham dataset (model training from scratch). We do not use a pre-trained model, perform fine-tuning, or apply hyperparameter tuning. The model uses Scikit-learn's default hyperparameters.

- Training from scratch: Training a newly initialized model using our dataset.

### 3. Sigmoid Function:

Sigmoid Function is used as an activation function in machine learning and neural networks for modeling binary classification problems, smoothing outputs, and introducing non-linearity into models.

Mathematically, sigmoid is represented as:

sigma(x) = 1 / (1 + e^(-x))

where, x is the input value and e is Euler's number(approx 2.718)

For multiple(two or more) Input Features we can use:

sigma(z) = 1 / (1 + e^(-z))

where, z weighted sum of input features and model coefficients.
weighted sum = sumation(weight * input value) + bias

![Sigmoid Function](Snapshots/Screenshot124600.png)

In machine learning, x could be a weighted sum of inputs in a neural network neuron or a raw score in logistic regression. If the output value is close to 1, it indicates high confidence in one class and if the value is close to 0, it indicates high confidence in the other class. 

The model uses a default classification threshold of 0.5:

- Probability >= 0.5: Predicts Class 1 (CHD).
- Probability < 0.5: Predicts Class 0 (No CHD).

---

## Model Performance

The Logistic Regression model achieved the following accuracy on the test dataset:

**Accuracy: 84.90%**

### Confusion Matrix

| Actual / Predicted | Predicted 0 | Predicted 1 |
|--------------------|-------------|-------------|
| Actual 0           | 942 (TN)    | 9 (FP)      |
| Actual 1           | 161 (FN)    | 14 (TP)     |

### Classification Report

| Class      | Precision | Recall | F1-Score |
|------------|-----------|--------|----------|
| 0 - No CHD | 0.85      | 0.99   | 0.92     |
| 1 - CHD    | 0.61      | 0.08   | 0.14     |

![Confusion Matrix](Snapshots/Screenshot165113.png)

---

## Sample Prediction

The project includes a user-input prediction feature that accepts new patient health parameters.

**Example Input:**

| Parameter          | Value      |
|--------------------|------------|
| Age                | 61         |
| Sex                | Female (0) |
| Cigarettes per day | 30         |
| Total cholesterol  | 200        |
| Systolic BP        | 100        |
| Glucose            | 103        |

**Sample Output:**

```text
----- Predict Heart Disease for New Patient Information -----

Prediction (0 = No Heart Disease, 1 = Heart Disease): 0

Probability of Heart Disease: 17.0 %
```

The trained model predicts class `0` and produces an estimated class-1 probability of 17.0%.

---

## How to Run the Project

Follow these steps to download and run the Heart Disease Prediction project on your local system.

### 1. Clone the Repository

Open your terminal or command prompt and execute:

```bash
git clone https://github.com/your-username/Heart-Disease-Prediction.git
```

Navigate to the project directory:

```bash
cd Heart-Disease-Prediction
```

### 2. Install Required Libraries

Make sure Python is installed on your system.

Install the required Python libraries using:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### 3. Open the Jupyter Notebook

Open the project notebook:

```bash
jupyter notebook Heart_Disease_Prediction.ipynb
```

Alternatively, you can open the notebook using Visual Studio Code or upload it to Google Colab.

### 4. Configure the Dataset Path

The original Framingham dataset is available inside the `Heart_Disease_Prediction_Dataset` folder.

If running the notebook locally, update the dataset path:

```python
disease_df = pd.read_csv(
    "Heart_Disease_Prediction_Dataset/framingham.csv"
)
```

**Note:** If you run the notebook in Google Colab, upload the project folder to your Google Drive and update the dataset path according to its location.

### 5. Execute the Notebook

Run all notebook cells sequentially, starting from importing the required libraries and data preprocessing to model training and evaluation.

The notebook will:

1. Load and preprocess the Framingham dataset.
2. Perform exploratory data analysis (EDA).
3. Split the dataset into training and testing sets.
4. Scale the selected input features.
5. Train the Logistic Regression model.
6. Evaluate the model using accuracy, classification report, and confusion matrix.
7. Accept new patient information and generate predictions.

### 6. Test with New Patient Information

At the final step, enter the patient's health-related information when prompted:

- Age
- Sex (1 = Male, 0 = Female)
- Cigarettes Per Day
- Total Cholesterol
- Systolic Blood Pressure
- Glucose Level

The trained model will display the predicted class and estimated probability of CHD.

**Note:** The GIF demonstrations and screenshots are provided in the repository for visualization purposes. They are not required to execute the notebook.

---

## Conclusion

This project demonstrates the application of **Machine Learning in healthcare-related predictive analytics** using the Framingham Heart Disease Dataset.

We developed a **Logistic Regression classification model** to predict the 10-year risk of Coronary Heart Disease (CHD) using six patient health-related features: age, gender, cigarettes per day, total cholesterol, systolic blood pressure, and glucose level.

The model achieved an overall accuracy of **84.90%** on the test dataset. Its performance was evaluated using a confusion matrix, precision, recall, and F1-score.

Additionally, we implemented a new-patient prediction system that accepts user inputs and displays the predicted class along with its estimated probability.

Through this project, we gained practical experience in data preprocessing, exploratory data analysis, feature scaling, supervised learning, Logistic Regression, model evaluation, and prediction on unseen data.

---

## Future Improvements

- Improve recall for positive CHD cases.
- Handle class imbalance using suitable techniques such as class weighting or resampling.
- Use cross-validation for more reliable model evaluation.
- Compare Logistic Regression with other classification algorithms.
- Develop a simple web interface for user-friendly predictions.

---

## Disclaimer

This project is developed for educational and learning purposes. Its predictions are generated by a Machine Learning model and should not be considered medical advice, a clinical diagnosis, or a validated assessment of an individual's actual heart disease risk.

---

## Author

**Avinash Patidar**

---


