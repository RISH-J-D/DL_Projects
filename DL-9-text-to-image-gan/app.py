import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("Text to Image Generator (Simple)")

text = st.text_input("Enter shape (circle, square, triangle)")

if st.button("Generate Image"):

    img = np.zeros((100,100))

    if text.lower() == "square":
        img[30:70,30:70] = 1

    elif text.lower() == "circle":
        for i in range(100):
            for j in range(100):
                if (i-50)**2 + (j-50)**2 < 20**2:
                    img[i,j] = 1

    elif text.lower() == "triangle":
        for i in range(50):
            img[50+i,50-i:50+i] = 1

    fig, ax = plt.subplots()
    ax.imshow(img, cmap="gray")
    ax.axis("off")

    st.pyplot(fig)