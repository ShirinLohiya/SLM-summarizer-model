import streamlit as st
import os
import torch
from model import ShortSumModel
from train import train_model
import time

# Page configuration
st.set_page_config(
    page_title="Minimalist SLM Summarizer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        box-shadow: 0 4px 15px rgba(76, 175, 80, 0.4);
    }
    .status-box {
        padding: 20px;
        border-radius: 15px;
        background-color: #1e2130;
        border: 1px solid #3e414f;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.title("SLM Trainer")
   

    with st.sidebar:
        st.header("Configuration")
        model_name = st.selectbox("Base Model", ["t5-small", "google/flan-t5-small"])
        epochs = st.slider("Training Epochs", 1, 10, 3)
        
        st.divider()
       

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("1. Upload & Train")
        uploaded_file = st.file_uploader("Upload a document (.txt)", type=("txt"))
        
        if uploaded_file is not None:
            # Save uploaded file
            with open("temp_doc.txt", "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            st.success("Document uploaded successfully!")
            
            if st.button("Train Model on this Document"):
                with st.status("Training SLM...", expanded=True) as status:
                    st.write("Preparing dataset (generating pseudo-labels)...")
                    # In a real app, we'd pass epochs and model_name to train_model
                    # For this demo, we'll run the training script
                    start_time = time.time()
                    try:
                        # Note: In a production environment, this might be a background task
                        train_model("temp_doc.txt", output_dir="./trained_model")
                        duration = time.time() - start_time
                        status.update(label=f"Training complete in {duration:.1f}s!", state="complete", expanded=False)
                        st.session_state['model_ready'] = True
                    except Exception as e:
                        status.update(label="Training failed", state="error")
                        st.error(f"Error: {str(e)}")

    with col2:
        st.subheader("2. Summarize")
        
        # Check if model is trained or exists
        model_path = "./trained_model" if os.path.exists("./trained_model") else None
        
        input_text = st.text_area("Paste text to summarize:", height=200, placeholder="Enter long text here...")
        
        if st.button("✨ Summarize In Minimal Words"):
            if not input_text:
                st.warning("Please enter some text first.")
            else:
                with st.spinner("Generating summary..."):
                    try:
                        # Load the best available model
                        current_model_path = "./trained_model" if os.path.exists("./trained_model") else model_name
                        slm = ShortSumModel.load(current_model_path) if os.path.exists(current_model_path) else ShortSumModel(current_model_path)
                        
                        summary = slm.summarize(input_text)
                        
                        st.markdown("#### Result:")
                        st.markdown(f"> **{summary}**")
                        
                        input_words = len(input_text.split())
                        word_count = len(summary.split())
                        compression = 100 * (1 - word_count / input_words) if input_words > 0 else 0
                        
                        col_a, col_b = st.columns(2)
                        col_a.metric("Length", f"{word_count} words")
                        col_b.metric("Compression", f"{compression:.1f}%")
                    except Exception as e:
                        st.error(f"Error during summarization: {str(e)}")

    st.divider()

if __name__ == "__main__":
    main()
