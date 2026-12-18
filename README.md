# 🏠 Smart House Price Prediction System

## 📌 Project Overview

The Smart House Price Prediction System is a Machine Learning web application developed using Python and Streamlit.

It predicts the estimated price of a house based on different property details such as area, number of bedrooms, bathrooms, stories, parking facilities, and furnishing status.

The application uses a trained Linear Regression model to generate house price predictions through a simple and interactive user interface.

## 🚀 Features

- Predict house prices based on property details
- Interactive and user-friendly interface
- Machine Learning-based price prediction
- Dark-themed property details section
- Estimated price display with a modern UI
- Real-time prediction using a trained model

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Linear Regression
- Streamlit
- Joblib

## 📂 Project Structure

```text
Smart-House-Price-Prediction/
│
├── app.py
├── train_model.py
├── house_price_model.pkl
├── Housing.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Smart-House-Price-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Smart-House-Price-Prediction
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Train the Machine Learning Model

```bash
python train_model.py
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🧠 Machine Learning Model

The project uses Linear Regression to estimate house prices based on the input property features.

The model is trained using a housing dataset and evaluated using regression performance metrics.

## 🎯 Project Objective

The objective of this project is to demonstrate the practical implementation of Machine Learning in real estate price prediction through an interactive web application.

## 👩‍💻 Developer

kishore s

B.Tech Information Technology

## 📌 Future Enhancements

- Improve prediction accuracy using advanced regression algorithms
- Add visual analytics and price comparison charts
- Deploy the application online
- Enhance the user interface with additional real estate features
