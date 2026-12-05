from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
from PIL import Image, UnidentifiedImageError

# import model
from src.models.classify import classify_driver

# set up titles
st.set_page_config(page_title="Driver Behavior Classifier")
st.title("Driver Behavior Classifier")
st.write("Upload a driver image to estimate their behavior.")

image_type = st.radio(
  "Image type",
  options=["cabin", "face"],
  format_func=lambda value:{
    "cabin": "Cabin - whole driver seat",
    "face": "Face = close-up of face",
  }[value],
  horizontal=True,
)

st.caption(
  "Cabin images are checked for distraction. "
  "Face images are checked for drowsiness."
)

# initialize file image uploader
uploaded = st.file_uploader(
  "Choose an image",
  # formats that the user can upload
  type=["jpg","jpeg","png"]
)

if uploaded is not None:
  # upload image
  try:
    # convert image to RGB
    image = Image.open(uploaded).convert("RGB")
    st.image(image,caption="Uploaded image", width=450)
  except (UnidentifiedImageError, OSError):
    st.error("This file couldn't be opened as an image")
    st.stop()
  
  # trigger a button to analyze and classify the image once uploaded
  if st.button("Analyze image", type="primary"):
    try:
      with st.spinner("Analyzing image..."):
        with TemporaryDirectory() as folder:
          image_path = Path(folder) / "upload.jpg"
          image.save(image_path, format="JPEG")
          result = classify_driver(image_path, image_type)

    except Exception:
      st.error(
        "Prediction failed. Check your model, dependencies, "
        "and configuration."
      )
      st.stop()

    if result.get("error"):
      st.error(result["headline"])
      st.write(result["message"])
    else:
      st.subheader(result["headline"])

      if result["overall"] == "unable to determine":
        st.warning(result["message"])
      else:
        st.write(result["message"])

      st.metric(
        "Confidence",
        f'{result["confidence"]:.1%}'
      )

    with st.expander("View prediction details"):
      st.json(result)

st.caption("Predictions are estimates, not guaranteed conclusions")