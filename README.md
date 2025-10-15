# 🌲 Random Forest Training App

A comprehensive web application for Random Forest model training, evaluation, and deployment built with Streamlit. This app provides a complete machine learning workflow with advanced features including validation accuracy, hyperparameter optimization, and unseen data testing.

## ✨ Features

### 🎯 Core Functionality
- **CSV Data Upload** - Easy drag-and-drop data import
- **Feature Selection** - Interactive multi-select for input features
- **Target Selection** - Support for both single and multi-output classification
- **Data Normalization** - Optional Min-Max scaling
- **Real-time Visualization** - Correlation heatmaps and data previews

### 🔬 Advanced Machine Learning
- **3-Way Data Split** - Training (60%) / Validation (20%) / Test (20%)
- **Cross-Validation** - 5-fold stratified cross-validation with statistics
- **Validation Accuracy** - Proper validation set evaluation
- **Multi-Output Classification** - Handle multiple target variables simultaneously
- **Feature Importance Analysis** - Understand model decision-making

### 🚀 Model Optimization
- **Hyperparameter Tuning** - Automated grid search for best parameters
- **Performance Analysis** - Estimators vs accuracy, depth vs performance analysis
- **Best Model Retraining** - One-click optimization with discovered parameters
- **Cross-Validation Scoring** - Robust performance estimation

### 🔮 Production Features
- **Unseen Data Testing** - Upload and predict on completely new data
- **Model Generalization** - Test real-world performance
- **Prediction Export** - Download results as CSV
- **Performance Evaluation** - Complete metrics on unseen data

### 📊 Comprehensive Evaluation
- **Three Evaluation Tabs** - Training, Validation, and Test performance
- **Confusion Matrices** - Visual classification results
- **Classification Reports** - Precision, Recall, F1-score metrics
- **Performance Visualizations** - Charts and graphs for model analysis

## 🚀 Live Demo

**[Try the app live on Streamlit Cloud!](https://your-app-url.streamlit.app)** *(Update this link after deployment)*

## 📋 Requirements

- Python 3.7+
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn

## 🛠️ Installation

### Option 1: Clone from GitHub
```bash
git clone https://github.com/your-username/random-forest-training-app.git
cd random-forest-training-app
pip install -r requirements.txt
streamlit run streamlit_rf_training.py
```

### Option 2: Local Setup
```bash
# Install dependencies
pip install streamlit pandas numpy matplotlib seaborn scikit-learn

# Run the app
streamlit run streamlit_rf_training.py
```

## 📖 Usage Guide

### Step 1: Upload Data
- Click "Choose a CSV file" to upload your dataset
- Preview your data in the expandable sections
- Check data types and shape information

### Step 2: Configure Features
- **Features**: Select input variables (X)
- **Targets**: Select output variables (Y) - supports multiple targets!
- Choose normalization if needed

### Step 3: Model Settings
- **Train Ratio**: Adjust training/test split (50%-90%)
- **Estimators**: Number of trees (10-200)
- **Max Depth**: Tree depth limit (1-20 or None)

### Step 4: Train Model
- Click "🚀 Train Model" to start training
- View Training, Validation, and Test accuracy
- Check Cross-Validation results

### Step 5: Performance Analysis
- **Estimators vs Performance**: Find optimal number of trees
- **Max Depth Analysis**: Determine best depth setting
- **Train Ratio Analysis**: Optimize data split

### Step 6: Detailed Evaluation
- **📊 Training Performance**: Training set metrics
- **✅ Validation Performance**: Validation set analysis
- **🎯 Test Performance**: Final test results

### Step 7: Find Best Parameters
- Click "🔍 Auto-Find Best Parameters" for automated optimization
- Review best combination and performance score
- Retrain with optimal settings

### Step 8: Test Unseen Data
- Upload new CSV file for prediction
- Get predictions on completely unseen data
- Download results and evaluate performance

## 📊 Supported Data Formats

- **CSV files** with headers
- **Numerical and categorical features**
- **Single or multiple target variables**
- **Classification tasks** (regression coming soon)

## 🎯 Use Cases

- **Educational**: Learn Random Forest concepts interactively
- **Research**: Quick model prototyping and evaluation
- **Business**: Classification problems with performance analysis
- **Data Science**: Complete ML workflow with validation
- **Production**: Model testing and deployment preparation

## 🔧 Technical Details

### Model Architecture
- **Random Forest Classifier** from scikit-learn
- **MultiOutputClassifier** for multiple targets
- **Stratified sampling** for balanced splits
- **Cross-validation** for robust evaluation

### Performance Metrics
- **Accuracy Score** for overall performance
- **Precision, Recall, F1-Score** for detailed analysis
- **Confusion Matrix** for classification visualization
- **Feature Importance** for model interpretation

### Data Processing
- **Min-Max Scaling** for normalization
- **Stratified splits** to maintain class distribution
- **Automatic preprocessing** for consistent scaling

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Streamlit** for the amazing web app framework
- **Scikit-learn** for machine learning algorithms
- **Matplotlib & Seaborn** for beautiful visualizations
- **Pandas & NumPy** for data manipulation

## 📧 Contact

- **GitHub**: [@your-username](https://github.com/your-username)
- **Email**: your.email@example.com

---

**Made with ❤️ using Streamlit**

---

## 🔄 Version History

- **v1.0.0** - Initial release with basic Random Forest training
- **v2.0.0** - Added validation accuracy and cross-validation
- **v3.0.0** - Added hyperparameter optimization and unseen data testing

## 📱 Screenshots

*Add screenshots of your app here after deployment*

## 🚀 Future Enhancements

- [ ] Regression support
- [ ] More algorithms (XGBoost, SVM, etc.)
- [ ] Advanced feature engineering
- [ ] Model comparison tools
- [ ] Automated report generation