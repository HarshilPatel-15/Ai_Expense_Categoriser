# AI Expense Categorizer (Local LLM)

A Streamlit application that automatically categorizes expenses using local Ollama LLM and detects anomalies.

## Features

- Upload CSV files with expense data
- Automatic categorization using local Ollama (llama3 model)
- Anomaly detection based on multiple rules
- Summary reports and visualizations
- Download processed results

## Setup

1. Install Ollama and pull llama3:
   ```bash
   ollama pull llama3
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the app:
   ```bash
   streamlit run app.py
   ```

## CSV Format

Required columns:
- `date`: Transaction date
- `amount`: Transaction amount (numeric)
- `description`: Transaction description

## Categories

The AI classifies expenses into:
- Travel
- Meals
- Software
- Utilities
- Office Supplies
- Marketing
- Subscriptions
- Other

## Anomaly Detection

The app detects anomalies based on:
- Amount outliers (mean + 3*std)
- Duplicate transactions
- Low classification confidence (< 0.5)
