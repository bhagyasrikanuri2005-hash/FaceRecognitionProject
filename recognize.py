import cv2
import os
import csv
from datetime import datetime

# Main images folder
path = "images"

# Get registered person names
person_names = sorted(
    [
        folder for folder in os.listdir(path)
        if os.path.isdir(os.path.join(path, folder))
    ]
)

if not person_names:
    print("Error: No registered people found.")
    exit()

# Haar Cascade face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

# Attendance file
attendance_file = "attendance.csv"


# Function to mark attendance
def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")

    # Create attendance file if it does not exist
    if not os.path.exists(attendance_file):
        with open(attendance_file, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Name", "Date", "Time", "Status"])

    # Check whether person is already marked today
    with open(attendance_file, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["Name"] == name and row["Date"] == today:
                return

    # Add new attendance entry
    with open(attendance_file, "a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([name, today, current_time, "Present"])

    print(f"Attendance marked: {name} - {today} {current_time}")


# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("\nFace Recognition Attendance System Started")
print("Press 'q' to exit.\n")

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

        face = gray[y:y+h, x:x+w]

        # Predict person
        label, confidence = recognizer.predict(face)

        # Lower confidence value = better match
        if confidence < 50 and label < len(person_names):

            name = person_names[label]

            # Mark attendance
            mark_attendance(name)

            display_text = f"{name}"

        else:
            name = "Unknown"
            display_text = "Unknown"

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Display name
        cv2.putText(
            frame,
            display_text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Display webcam window
    cv2.imshow("Face Recognition Attendance System", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Release resources
camera.release()
cv2.destroyAllWindows()

print("\nFace Recognition Attendance System stopped.")