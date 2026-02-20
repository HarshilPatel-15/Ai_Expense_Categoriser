import streamlit as st
import pandas as pd
import requests
import json
import numpy as np
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib import colors

# Constants
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"
DEFAULT_CATEGORIES = ["Travel", "Meals", "Software", "Utilities", "Office Supplies", "Marketing", "Subscriptions", "Other"]

def load_csv(uploaded_file):
    """Load and validate CSV file"""
    try:
        df = pd.read_csv(uploaded_file)
        
        # Validate required columns
        required_columns = ['date', 'amount', 'description']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            st.error(f"Missing required columns: {', '.join(missing_columns)}")
            return None
        
        # Data cleaning
        df = df.copy()
        df['description'] = df['description'].astype(str).str.lower().str.strip()
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        
        # Drop rows with invalid amounts
        df = df.dropna(subset=['amount'])
        
        # Convert date
        try:
            df['date'] = pd.to_datetime(df['date'])
        except:
            st.error("Invalid date format in CSV")
            return None
        
        # Drop completely empty rows
        df = df.dropna(how='all')
        
        if df.empty:
            st.error("No valid data found in CSV")
            return None
            
        return df
        
    except Exception as e:
        st.error(f"Error loading CSV: {str(e)}")
        return None

def classify_expense(description, amount, categories):
    """Classify expense using Ollama LLM"""
    categories_str = ", ".join(categories)
    prompt = f"""You are an expense classifier.

Allowed categories:
{categories_str}

Return ONLY valid JSON:

{{
  "category": "...",
  "confidence": 0.0
}}

Expense:
Description: {description}
Amount: {amount}"""
    
    try:
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0}
        }
        
        response = requests.post(OLLAMA_URL, json=payload, timeout=30)
        response.raise_for_status()
        
        result = response.json()
        llm_output = result.get('response', '').strip()
        
        # Try to extract JSON from LLM output
        try:
            # Find JSON in the response
            start_idx = llm_output.find('{')
            end_idx = llm_output.rfind('}') + 1
            if start_idx != -1 and end_idx != -1:
                json_str = llm_output[start_idx:end_idx]
                parsed = json.loads(json_str)
                
                category = parsed.get('category', 'Other')
                confidence = float(parsed.get('confidence', 0.0))
                
                # Validate category
                if category not in categories:
                    category = "Other"
                    confidence = 0.0
                    
                return category, confidence
            else:
                return "Other", 0.0
                
        except json.JSONDecodeError:
            return "Other", 0.0
            
    except Exception as e:
        st.warning(f"LLM classification failed for '{description}': {str(e)}")
        return "Other", 0.0

def detect_anomalies(df):
    """Detect anomalies in expense data"""
    df = df.copy()
    
    # Initialize anomaly columns
    df['anomaly'] = False
    df['anomaly_reason'] = ""
    
    # Rule 1: Amount outliers (mean + 3*std)
    mean_amount = df['amount'].mean()
    std_amount = df['amount'].std()
    
    if std_amount > 0:
        amount_outliers = df['amount'] > (mean_amount + 3 * std_amount)
        df.loc[amount_outliers, 'anomaly'] = True
        df.loc[amount_outliers, 'anomaly_reason'] = df.loc[amount_outliers, 'anomaly_reason'] + "High amount outlier; "
    
    # Rule 2: Duplicate description + amount
    duplicate_mask = df.duplicated(subset=['description', 'amount'], keep=False)
    df.loc[duplicate_mask, 'anomaly'] = True
    df.loc[duplicate_mask, 'anomaly_reason'] = df.loc[duplicate_mask, 'anomaly_reason'] + "Duplicate transaction; "
    
    # Rule 3: Low confidence
    low_confidence = df['confidence'] < 0.5
    df.loc[low_confidence, 'anomaly'] = True
    df.loc[low_confidence, 'anomaly_reason'] = df.loc[low_confidence, 'anomaly_reason'] + "Low classification confidence; "
    
    # Clean up anomaly_reason (remove trailing semicolon and space)
    df['anomaly_reason'] = df['anomaly_reason'].str.rstrip('; ').str.strip()
    
    return df

def generate_summary(df):
    """Generate summary statistics"""
    summary = {}
    
    # Total spend
    summary['total_spend'] = df['amount'].sum()
    
    # Spend per category
    category_spend = df.groupby('category')['amount'].sum().to_dict()
    summary['category_spend'] = category_spend
    
    # Percentage per category
    summary['category_percentage'] = {}
    for category, amount in category_spend.items():
        percentage = (amount / summary['total_spend']) * 100 if summary['total_spend'] > 0 else 0
        summary['category_percentage'][category] = percentage
    
    # Number of anomalies
    summary['anomaly_count'] = df['anomaly'].sum()
    summary['total_transactions'] = len(df)
    summary['anomaly_percentage'] = (summary['anomaly_count'] / summary['total_transactions']) * 100 if summary['total_transactions'] > 0 else 0
    
    return summary

def export_pdf(df, summary, anomalies):
    """Export expense report to PDF"""
    filename = "expense_report.pdf"
    doc = SimpleDocTemplate(filename, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    # Title
    title = Paragraph("Expense Report", styles['Title'])
    story.append(title)
    story.append(Spacer(1, 12))
    
    # Total spend
    total_text = Paragraph(f"Total Spend: ${summary['total_spend']:.2f}", styles['Heading2'])
    story.append(total_text)
    story.append(Spacer(1, 12))
    
    # Category table
    story.append(Paragraph("Spending by Category", styles['Heading2']))
    category_data = [['Category', 'Amount', 'Percentage']]
    for category, amount in summary['category_spend'].items():
        percentage = summary['category_percentage'].get(category, 0)
        category_data.append([category, f"${amount:.2f}", f"{percentage:.1f}%"])
    
    category_table = Table(category_data)
    category_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 14),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(category_table)
    story.append(Spacer(1, 12))
    
    # Anomalies table
    if not anomalies.empty:
        story.append(Paragraph("Anomalies Detected", styles['Heading2']))
        anomaly_data = [['Date', 'Description', 'Amount', 'Reason']]
        for _, row in anomalies.iterrows():
            anomaly_data.append([
                str(row['date']),
                row['description'][:30] + "..." if len(row['description']) > 30 else row['description'],
                f"${row['amount']:.2f}",
                row['anomaly_reason']
            ])
        
        anomaly_table = Table(anomaly_data)
        anomaly_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 14),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(anomaly_table)
    
    doc.build(story)
    return filename

def main():
    st.title("AI Expense Categorizer (Local LLM)")
    st.markdown("Upload a CSV file of expenses to automatically categorize transactions and detect anomalies using local Ollama LLM.")
    
    # Sidebar for categories
    st.sidebar.header("Expense Categories")
    default_categories_string = ", ".join(DEFAULT_CATEGORIES)
    user_input = st.sidebar.text_area(
        "Edit categories (comma separated)",
        value=default_categories_string,
        height=150
    )
    
    # Parse categories
    categories = [c.strip() for c in user_input.split(",") if c.strip()]
    if "Other" not in categories:
        categories.append("Other")
    
    st.sidebar.write(f"Current categories: {', '.join(categories)}")
    
    # File upload
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file is not None:
        # Load and validate CSV
        df_raw = load_csv(uploaded_file)
        
        if df_raw is not None:
            st.subheader("Raw Data")
            st.dataframe(df_raw)
            
            # Process button
            if st.button("Process Expenses"):
                with st.spinner("Processing expenses with AI..."):
                    # Classify expenses
                    df_processed = df_raw.copy()
                    categories_list = []
                    confidences = []
                    
                    progress_bar = st.progress(0)
                    total_rows = len(df_processed)
                    
                    for idx, row in df_processed.iterrows():
                        category, confidence = classify_expense(row['description'], row['amount'], categories)
                        categories_list.append(category)
                        confidences.append(confidence)
                        
                        # Update progress
                        progress = (idx + 1) / total_rows
                        progress_bar.progress(progress)
                    
                    df_processed['category'] = categories_list
                    df_processed['confidence'] = confidences
                    
                    # Add month column for trend analysis
                    df_processed["month"] = df_processed["date"].dt.to_period("M").astype(str)
                    
                    # Detect anomalies
                    df_with_anomalies = detect_anomalies(df_processed)
                    
                    # Generate summary
                    summary = generate_summary(df_with_anomalies)
                    
                    # Display results
                    st.success("Processing complete!")
                    
                    # Categorized data
                    st.subheader("Categorized Expenses")
                    display_df = df_with_anomalies[['date', 'description', 'amount', 'category', 'confidence']].copy()
                    display_df['confidence'] = display_df['confidence'].round(2)
                    st.dataframe(display_df)
                    
                    # Anomalies
                    st.subheader("Anomalies Detected")
                    anomalies_df = df_with_anomalies[df_with_anomalies['anomaly'] == True]
                    if not anomalies_df.empty:
                        anomaly_display = anomalies_df[['date', 'description', 'amount', 'category', 'anomaly_reason']].copy()
                        st.dataframe(anomaly_display)
                    else:
                        st.info("No anomalies detected.")
                    
                    # Summary metrics
                    st.subheader("Summary Report")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Spend", f"${summary['total_spend']:.2f}")
                    with col2:
                        st.metric("Total Transactions", summary['total_transactions'])
                    with col3:
                        st.metric("Anomalies", f"{summary['anomaly_count']} ({summary['anomaly_percentage']:.1f}%)")
                    
                    # Monthly trend analysis
                    st.subheader("Monthly Spending Trends")
                    monthly_summary = df_with_anomalies.groupby(["month","category"])["amount"].sum().reset_index()
                    st.dataframe(monthly_summary)
                    
                    # Pivot for bar chart
                    monthly_pivot = monthly_summary.pivot(index="month", columns="category", values="amount").fillna(0)
                    st.bar_chart(monthly_pivot)
                    
                    # Category breakdown
                    st.subheader("Spending by Category")
                    
                    category_data = []
                    for category in categories:
                        amount = summary['category_spend'].get(category, 0)
                        percentage = summary['category_percentage'].get(category, 0)
                        category_data.append({
                            'Category': category,
                            'Amount': amount,
                            'Percentage': percentage
                        })
                    
                    category_df = pd.DataFrame(category_data)
                    category_df = category_df[category_df['Amount'] > 0]  # Only show categories with spending
                    category_df['Amount'] = category_df['Amount'].round(2)
                    category_df['Percentage'] = category_df['Percentage'].round(1)
                    
                    st.dataframe(category_df)
                    
                    # Bar chart
                    if not category_df.empty:
                        chart_data = category_df.set_index('Category')['Amount']
                        st.bar_chart(chart_data)
                    
                    # Download processed CSV
                    st.subheader("Download Processed Data")
                    csv_data = df_with_anomalies.to_csv(index=False)
                    st.download_button(
                        label="Download Processed CSV",
                        data=csv_data,
                        file_name=f"processed_expenses_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                    
                    # PDF Export
                    st.subheader("PDF Report")
                    anomalies_df = df_with_anomalies[df_with_anomalies['anomaly'] == True]
                    pdf_file = export_pdf(df_with_anomalies, summary, anomalies_df)
                    
                    with open(pdf_file, "rb") as f:
                        st.download_button(
                            "Download PDF Report",
                            f,
                            file_name="expense_report.pdf",
                            mime="application/pdf"
                        )
    
    # Instructions
    with st.expander("CSV Format Requirements"):
        st.markdown("""
        Your CSV file must contain these columns:
        - **date**: Transaction date (any standard date format)
        - **amount**: Transaction amount (numeric)
        - **description**: Transaction description (text)
        
        Example:
        ```
        date,amount,description
        2024-01-15,25.50,Lunch at cafe
        2024-01-16,99.99,Software subscription
        2024-01-17,150.00,Flight to New York
        ```
        """)
    
    with st.expander("Categories"):
        st.markdown(f"""
        The AI will classify expenses into these categories:
        {', '.join([f'- {cat}' for cat in categories])}
        """)

if __name__ == "__main__":
    main()
