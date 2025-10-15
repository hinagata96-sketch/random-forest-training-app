#!/bin/bash

# Install required packages
echo "Installing required packages..."
pip install -r requirements.txt

# Run the Streamlit app
echo "Starting Streamlit app..."
streamlit run streamlit_rf_training.py
