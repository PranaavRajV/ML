# app.py
import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as T
import torchvision.models as models
import numpy as np
import urllib.request
from adversarial_shield import AdversarialShield

# ----------------------------------------------------------
# ✅ Load ImageNet class labels
# ----------------------------------------------------------
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
LABELS = urllib.request.urlopen(LABELS_URL).read().decode("utf-8").split("\n")

def get_label_name(idx):
    """Return class label name from ImageNet list."""
    if 0 <= idx < len(LABELS):
        return LABELS[idx]
    return str(idx)

# ----------------------------------------------------------
# Streamlit UI setup
# ----------------------------------------------------------
st.set_page_config(page_title="🧠 Adversarial Learning Demo", layout="wide")

st.title("🧠 Adversarial Learning Demo")
st.markdown("""
This app demonstrates **Adversarial Learning**: how neural networks can be fooled by small perturbations,  
and how defense mechanisms (shields) can help recover the correct classification.
""")

# Sidebar
st.sidebar.header("⚙️ Settings")
attack_type = st.sidebar.selectbox("Select Attack Type", ["FGSM", "PGD", "CW"])
model_choice = st.sidebar.selectbox("Select Model", ["resnet18", "vgg16", "densenet121"])
defense_type = st.sidebar.selectbox("Select Defense (Shield)", ["JPEG Compression", "Gaussian Denoising", "Autoencoder Purifier"])
epsilon = st.sidebar.slider(
    "Select Attack Strength (ε)", 
    min_value=0.001, 
    max_value=0.3, 
    value=0.03, 
    step=0.005,
    help="Higher epsilon = stronger attack"
)


st.sidebar.markdown("---")
st.sidebar.info("Upload one or more images to test adversarial attacks and defenses.")

uploaded_files = st.file_uploader(
    "📁 Upload one or more images", type=["jpg", "png", "jpeg"], accept_multiple_files=True
)

# ----------------------------------------------------------
# Main app logic
# ----------------------------------------------------------
if uploaded_files:
    st.markdown(f"""
    ### ⚔️ Experiment Summary
    - **Model:** `{model_choice}`
    - **Attack:** `{attack_type}`
    - **Defense:** `{defense_type}`
    ---
    """)
    
    shield = AdversarialShield()

    for uploaded_file in uploaded_files:
        st.markdown(f"## 🖼️ {uploaded_file.name}")
        image = Image.open(uploaded_file).convert("RGB")

        # Step 1: Original Prediction
        orig_label, orig_conf, img_tensor = shield.predict(image, model_choice)
        orig_name = get_label_name(orig_label)

        # Step 2: Adversarial Attack
        adv_tensor = shield.generate_adversary(img_tensor, model_choice, attack_type,epsilon)
        adv_image = T.ToPILImage()(adv_tensor.squeeze())
        adv_label, adv_conf, _ = shield.predict(adv_image, model_choice)
        adv_name = get_label_name(adv_label)

        # Step 3: Apply Shield (Defense)
        purified_tensor = shield.apply_shield(adv_tensor, defense_type)
        purified_image = T.ToPILImage()(purified_tensor.squeeze())
        purified_label, purified_conf, _ = shield.predict(purified_image, model_choice)
        purified_name = get_label_name(purified_label)

        # Step 4: Display results
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(image, caption=f"🟢 Original: {orig_name} ({orig_conf:.2f})", use_container_width=True)
        with col2:
            st.image(adv_image, caption=f"🔴 Adversarial: {adv_name} ({adv_conf:.2f})", use_container_width=True)
        with col3:
            st.image(purified_image, caption=f"🛡️ After Shield: {purified_name} ({purified_conf:.2f})", use_container_width=True)

        # Step 5: Summary
        st.markdown(f"""
        **🧾 Results Summary**
        - Original → `{orig_name}`
        - After Attack → `{adv_name}`
        - After Shield → `{purified_name}`
        - Epsilon (ε) → `{epsilon}`
        ---
        """)

else:
    st.info("👆 Upload images to start your adversarial defense experiment.")

# ----------------------------------------------------------
# Footer
# ----------------------------------------------------------
st.markdown("""
---
👩‍💻 **Developed by:** Nitharshna\nPranav  
🧠 Demonstration of adversarial attacks and defenses using PyTorch + Streamlit.
""")
