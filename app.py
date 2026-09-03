import cv2
import os

# Haar Cascade face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Ask for person's name
person_name = input("Enter person name: ").strip()

if not person_name:
    print("Error: Person name cannot be empty.")
    exit()

# Create a separate folder for each person
person_folder = os.path.join("images", person_name)
os.makedirs(person_folder, exist_ok=True)

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open webcam.")
    exit()

count = 0
max_images = 20

print(f"\nCapturing face images for: {person_name}")
print("Look at the camera.")
print("Press 'q' to stop.\n")

while True:
    ret, frame = camera.read()

    if not ret:
        print("Error: Could not read from webcam.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        # Extract detected face
        face = gray[y:y+h, x:x+w]

        # Save face image inside person's folder
        image_path = os.path.join(
            person_folder,
            f"face_{count + 1}.jpg"
        )

        cv2.imwrite(image_path, face)
        count += 1

        # Draw rectangle around detected face
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Display captured image count
        cv2.putText(
            frame,
            f"Images: {count}/{max_images}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Stop after collecting required images
        if count >= max_images:
            break

    cv2.imshow("Capturing Faces", frame)

    # Press Q to stop manually
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    if count >= max_images:
        break

# Release resources
camera.release()
cv2.destroyAllWindows()

print(f"\n{count} face images saved successfully for {person_name}!")
print(f"Images saved in: {person_folder}")