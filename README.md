# Face Recognition Based Attendance System using Python & OpenCV

## Project Overview

This project is a real-time Face Recognition Based Attendance System developed using Python and OpenCV. The system captures face images through a webcam, creates separate datasets for multiple people, trains an LBPH Face Recognizer model, and recognizes registered faces in real time.

When a registered person is recognized, their attendance is automatically recorded in an attendance CSV file with the date and time.

## Features

- Real-time face detection using webcam
- Face image capture for multiple people
- Separate face datasets for each registered person
- LBPH Face Recognizer training
- Real-time face recognition
- Displays the recognized person's name
- Unknown face detection
- Automatic attendance marking
- Records date and time of attendance
- Prevents duplicate attendance for the same person on the same day

## Technologies Used

- Python
- OpenCV
- NumPy
- CSV
- Datetime
- Haar Cascade
- LBPH Face Recognizer

## Project Structure

FaceRecognitionProject/

├── images/
│   ├── Dhoni/
│   └── Virat/
├── app.py
├── train.py
├── recognize.py
├── trainer.yml
├── attendance.csv
└── README.md

## How to Run

### Step 1: Capture Face Images

Run:

    py -3.13 app.py

Enter the person's name when prompted.

The system creates a separate folder inside the `images` folder and captures face images using the webcam.

### Step 2: Train the Model

Run:

    py -3.13 train.py

The system trains the LBPH face recognition model using the registered people's face images and generates `trainer.yml`.

### Step 3: Run Face Recognition and Attendance

Run:

    py -3.13 recognize.py

The webcam opens and recognizes registered people in real time.

When a person is recognized, their attendance is automatically recorded in `attendance.csv`.

## Attendance

The attendance file contains:

- Name
- Date
- Time
- Status

Example:

    Name,Date,Time,Status
    Dhoni,2026-09-03,14:13:06,Present
    Virat,2026-09-03,14:14:21,Present

## Author

Kanuri Bala Bhagya Sri