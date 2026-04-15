import streamlit as st
import cv2


def face_detection(color, min_neighbors, scale_factor, save_images):
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    cap = cv2.VideoCapture(0)
    image_placeholder = st.empty()

    i = 0  # counter for saved images

    while True:
        ret, frame = cap.read()

        if not ret:
            st.warning('Failed to capture frame')
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors
        )

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Save image if enabled
        if save_images:
            cv2.imwrite(f'saved_image_{i}.jpg', frame)
            i += 1

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_placeholder.image(rgb_frame)

        # Break loop (Streamlit doesn't handle waitKey well, so we limit frames)
        if i > 50:  # prevents infinite loop in Streamlit
            break

    cap.release()


def main():
    st.title('Face Detection App (Viola-Jones)')

    # ✅ Instructions
    st.markdown("""
    ### 📌 Instructions:
    - Click **"Detect Face"** to start the webcam.
    - Use the controls below to customize detection:
        - 🎨 Choose rectangle color
        - 🔍 Adjust detection sensitivity
        - 💾 Enable/disable saving images
    - The app will automatically stop after a short time.
    """)

    # ✅ Color picker
    color_val = st.color_picker('Choose rectangle color', '#00FF00')

    R = int(color_val[1:3], 16)
    G = int(color_val[3:5], 16)
    B = int(color_val[5:7], 16)

    color = (B, G, R)  # OpenCV uses BGR

    # ✅ Sliders
    min_neighbors = st.slider(
        'Min Neighbors',
        min_value=1,
        max_value=10,
        value=5,
        step=1
    )

    scale_factor = st.slider(
        'Scale Factor',
        min_value=1.1,
        max_value=2.0,
        value=1.3,
        step=0.1
    )

    # ✅ Save images toggle
    save_images = st.checkbox('Save detected images', value=False)

    # ✅ Start button
    if st.button("Detect Face"):
        face_detection(color, min_neighbors, scale_factor, save_images)


if __name__ == '__main__':
    main()