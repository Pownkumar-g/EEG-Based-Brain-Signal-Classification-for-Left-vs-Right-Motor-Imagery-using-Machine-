# ================================
# 1. IMPORTS
# ================================
import streamlit as st
import numpy as np
from scipy.io import loadmat
import tensorflow as tf
import os

MODEL_PATH = "eeg_model.h5"

# ================================
# 2. LOAD MODEL
# ================================
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
else:
    st.error("❌ Model not found! Please train and save model first.")
    st.stop()

# 🔥 IMPORTANT FIX (avoid optimizer error)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# ================================
# 3. SESSION STATE
# ================================
if "stage" not in st.session_state:
    st.session_state.stage = "upload"

if "new_X" not in st.session_state:
    st.session_state.new_X = None

# ================================
# 4. UI TITLE
# ================================
st.title("🧠 EEG Brain Signal Classifier")

# ================================
# 5. STAGE 1: UPLOAD + PREDICT
# ================================
if st.session_state.stage == "upload":

    uploaded_file = st.file_uploader("📁 Upload EEG .mat file", type=["mat"])

    if uploaded_file is not None:

        mat = loadmat(uploaded_file, struct_as_record=True)
        data = mat['data']

        new_X = []
        predictions = []

        for i in range(len(data[0])):
            trial = data[0][i]
            trial_data = trial[0][0]

            X_data = trial_data[0]
            start_pos = trial_data[1]

            for j in range(len(start_pos)):
                start = start_pos[j][0]
                end = start + 1000

                segment = X_data[start:end]

                if segment.shape[0] == 1000:
                    segment = segment / np.max(np.abs(segment))
                    new_X.append(segment)

        new_X = np.array(new_X)
        st.session_state.new_X = new_X

        # Predict
        for seg in new_X:
            seg = seg.reshape(1, 1000, new_X.shape[2])
            pred = model.predict(seg, verbose=0)

            if pred > 0.5:
                predictions.append("RIGHT")
            else:
                predictions.append("LEFT")

        final_pred = max(set(predictions), key=predictions.count)

        st.session_state.prediction = final_pred
        st.session_state.stage = "feedback"
        st.rerun()

# ================================
# 6. STAGE 2: SHOW RESULT + FEEDBACK
# ================================
elif st.session_state.stage == "feedback":

    st.success(f"🧠 Predicted Thought: {st.session_state.prediction}")

    st.subheader("👉 Is this prediction correct?")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("✅ Yes (Correct)"):
            st.session_state.stage = "continue"
            st.rerun()

    with col2:
        if st.button("❌ No (Wrong)"):
            st.session_state.stage = "learn"
            st.rerun()

# ================================
# 7. STAGE 3: LEARN IF WRONG
# ================================
elif st.session_state.stage == "learn":

    st.warning("⚠️ Prediction was wrong. Please give correct label.")

    label = st.radio("Select correct label:", ["LEFT", "RIGHT"])

    if st.button("🔄 Train Model"):

        user_label = 0 if label == "LEFT" else 1
        new_y = np.array([user_label] * len(st.session_state.new_X))

        st.write("🧠 Training model with new data...")

        model.fit(st.session_state.new_X, new_y, epochs=2, verbose=0)
        model.save(MODEL_PATH)

        st.success("✅ Model updated successfully!")

        st.session_state.stage = "continue"
        st.rerun()

# ================================
# 8. STAGE 4: CONTINUE OR EXIT
# ================================
elif st.session_state.stage == "continue":

    st.subheader("👉 What do you want to do next?")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔁 Continue"):
            st.session_state.stage = "upload"
            st.rerun()

    with col2:
        if st.button("❌ Exit"):
            st.session_state.stage = "stop"
            st.rerun()

# ================================
# 9. STOP
# ================================
elif st.session_state.stage == "stop":

    st.warning("👋 Session Ended. Refresh page to restart.")