import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk
import spacy
from nltk.corpus import stopwords
import joblib
import PyPDF2
import io
import docx
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go

# Download required NLTK data
try:
    nltk.download('stopwords', quiet=True)
except:
    pass

# Load spaCy model
try:
    nlp = spacy.load('en_core_web_sm')
except:
    st.error("Please install spaCy model: python -m spacy download en_core_web_sm")
    st.stop()

# Text preprocessing functions (same as notebook)
def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', '', str(text))
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text

def remove_stopwords(text):
    stop_words = set(stopwords.words('english'))
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def lemmatize_text(text):
    doc = nlp(text)
    return ' '.join([token.lemma_ for token in doc])

def preprocess(text):
    text = clean_text(text)
    text = remove_stopwords(text)
    text = lemmatize_text(text)
    return text

# File extraction functions
def extract_text_from_pdf(pdf_file):
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return ""

def extract_text_from_docx(docx_file):
    try:
        doc = docx.Document(docx_file)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading DOCX: {str(e)}")
        return ""

def extract_text_from_txt(txt_file):
    try:
        return txt_file.read().decode("utf-8")
    except Exception as e:
        st.error(f"Error reading TXT: {str(e)}")
        return ""

# Load trained model
@st.cache_resource
def load_model():
    try:
        model = joblib.load('resume_classifier_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        le = joblib.load('label_encoder.pkl')
        return model, vectorizer, le
    except Exception as e:
        st.error(f"Model files not found. Please train the model first. Error: {str(e)}")
        return None, None, None

# Prediction function
def predict_category(resume_text, model, vectorizer, le):
    # Preprocess the text
    cleaned_text = preprocess(resume_text)
    
    # Vectorize the text
    text_vectorized = vectorizer.transform([cleaned_text])
    
    # Predict
    prediction = model.predict(text_vectorized)[0]
    prediction_proba = model.predict_proba(text_vectorized)[0]
    
    # Get category name
    category = le.inverse_transform([prediction])[0]
    
    # Get confidence scores for all categories
    categories = le.classes_
    confidence_scores = dict(zip(categories, prediction_proba))
    
    return category, confidence_scores

# Main Streamlit app
def main():
    st.set_page_config(
        page_title="Resume Category Predictor",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .confidence-bar {
        background-color: #e0e0e0;
        border-radius: 5px;
        height: 20px;
        margin: 5px 0;
    }
    .confidence-fill {
        background-color: #1f77b4;
        height: 100%;
        border-radius: 5px;
        transition: width 0.3s ease;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<h1 class="main-header">🎯 Resume Category Predictor</h1>', unsafe_allow_html=True)
    
    # Load model
    model, vectorizer, le = load_model()
    
    if model is None:
        st.error("❌ Model files not found! Please run the training notebook first.")
        st.info("📝 Make sure you have the following files:")
        st.code("resume_classifier_model.pkl\ntfidf_vectorizer.pkl\nlabel_encoder.pkl")
        return
    
    # Sidebar
    st.sidebar.header("📁 Upload Options")
    input_method = st.sidebar.radio(
        "Choose input method:",
        ["📄 Upload File", "📝 Paste Text"]
    )
    
    resume_text = ""
    
    if input_method == "📄 Upload File":
        st.header("📄 Upload Your Resume")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["pdf", "docx", "txt"],
            help="Supported formats: PDF, DOCX, TXT"
        )
        
        if uploaded_file is not None:
            with st.spinner("🔄 Extracting text from file..."):
                if uploaded_file.type == "application/pdf":
                    resume_text = extract_text_from_pdf(uploaded_file)
                elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                    resume_text = extract_text_from_docx(uploaded_file)
                elif uploaded_file.type == "text/plain":
                    resume_text = extract_text_from_txt(uploaded_file)
                
                if resume_text.strip():
                    st.success("✅ Text extracted successfully!")
                    
                    # Show extracted text preview
                    with st.expander("📋 Preview Extracted Text"):
                        st.text_area("Extracted Text:", resume_text[:1000] + "..." if len(resume_text) > 1000 else resume_text, height=200)
                else:
                    st.error("❌ No text could be extracted from the file.")
    
    else:  # Paste Text
        st.header("📝 Paste Your Resume Text")
        resume_text = st.text_area(
            "Paste your resume text here:",
            height=300,
            placeholder="Paste your resume content here..."
        )
    
    # Prediction section
    if resume_text.strip():
        st.markdown("---")
        st.header("🔮 Prediction Results")
        
        with st.spinner("🤖 Analyzing resume..."):
            category, confidence_scores = predict_category(resume_text, model, vectorizer, le)
        
        # Main prediction result
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("### 🎯 Predicted Category")
            st.markdown(f'<div class="prediction-box"><h2 style="color: #1f77b4;">{category}</h2></div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown("### 📊 Confidence Score")
            max_confidence = max(confidence_scores.values())
            st.metric("Confidence", f"{max_confidence:.1%}")
            
            # Progress bar for confidence
            st.progress(max_confidence)
        
        # Detailed confidence scores
        st.markdown("### 📈 All Categories Confidence")
        
        # Sort categories by confidence
        sorted_scores = sorted(confidence_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Create bar chart
        categories = [item[0] for item in sorted_scores[:10]]  # Top 10
        confidences = [item[1] for item in sorted_scores[:10]]
        
        fig = go.Figure(data=[
            go.Bar(
                x=confidences,
                y=categories,
                orientation='h',
                marker_color=['#1f77b4' if cat == category else '#d3d3d3' for cat in categories]
            )
        ])
        
        fig.update_layout(
            title="Top 10 Category Predictions",
            xaxis_title="Confidence Score",
            yaxis_title="Category",
            height=400,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed table
        st.markdown("### 📋 Detailed Confidence Scores")
        df_scores = pd.DataFrame(sorted_scores, columns=['Category', 'Confidence'])
        df_scores['Confidence'] = df_scores['Confidence'].apply(lambda x: f"{x:.3f}")
        st.dataframe(df_scores, use_container_width=True)
        
        # Insights
        st.markdown("### 💡 Insights")
        if max_confidence > 0.8:
            st.success(f"✅ High confidence prediction! The model is {max_confidence:.1%} confident this resume belongs to the '{category}' category.")
        elif max_confidence > 0.6:
            st.warning(f"⚠️ Moderate confidence prediction. The model is {max_confidence:.1%} confident this resume belongs to the '{category}' category.")
        else:
            st.error(f"❌ Low confidence prediction. The model is only {max_confidence:.1%} confident. Consider reviewing the resume content.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.8rem;">
    Built with ❤️ using Streamlit | Resume Category Predictor
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
