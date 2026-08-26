# Pattern Matching & Machine Vision Inspection System

A Python-based machine vision inspection system designed for pattern matching, object detection, object counting, and automated inspection using OpenCV and ORB feature matching.

The system provides separate **Developer** and **Customer** interfaces for configuring, training, and running image inspections.

---

## Features

### Developer Interface

- Master image selection
- Editable Region of Interest (ROI)
- Rectangle, Circle, and Polygon ROI support
- ROI zoom and mouse-based navigation
- Pattern training
- ORB feature extraction
- Feature matching
- Homography-based object detection
- Matching threshold configuration
- Angle tolerance configuration
- Image preprocessing filters
- Filter preview
- Single-filter selection
- Pattern configuration saving
- Customer page access

### Customer Interface

- Test image loading
- Folder inspection
- Run next image
- Continuous image inspection
- STOP control
- Object counting
- Expected object count
- Automatic OK / NG result
- Samples tested counter
- Total objects detected counter
- Saved Developer configuration support
- Mouse-wheel scrolling
- Company branding

### Image Filters

The Developer interface supports image preprocessing filters such as:

- Gaussian Blur
- Median Blur
- Bilateral Filter
- CLAHE / Contrast Enhancement
- Threshold
- Adaptive Threshold
- Canny Edge Detection
- Sharpen
- Brightness
- Contrast

Only one primary image filter can be selected at a time.

---

## System Workflow

```text
                 ┌──────────────────┐
                 │    Login Page    │
                 └────────┬─────────┘
                          │
             ┌────────────┴────────────┐
             │                         │
             ▼                         ▼
     ┌───────────────┐         ┌───────────────┐
     │   Developer   │         │   Customer    │
     │      UI       │         │      UI       │
     └───────┬───────┘         └───────┬───────┘
             │                         │
             ▼                         │
      Master Image                    │
             │                         │
             ▼                         │
        Select ROI                    │
             │                         │
             ▼                         │
      Select Filter                   │
             │                         │
             ▼                         │
       Train Pattern                  │
             │                         │
             ▼                         │
       Save Configuration ────────────┘
                                       │
                                       ▼
                                Test Image / Folder
                                       │
                                       ▼
                                  Pre-processing
                                       │
                                       ▼
                                ORB Feature Matching
                                       │
                                       ▼
                                  Object Detection
                                       │
                                       ▼
                                    Counting
                                       │
                                       ▼
                                  OK / NG Result
```
Image Processing Pipeline
```text
Input Image
     │
     ▼
Selected Preprocessing Filter
     │
     ▼
ROI / Pattern Region
     │
     ▼
ORB Feature Extraction
     │
     ▼
Feature Matching
     │
     ▼
Homography Validation
     │
     ▼
Object Detection
     │
     ▼
Object Count
     │
     ▼
Expected Count Comparison
     │
     ▼
OK / NG Result
```
Technologies Used
Python
OpenCV
NumPy
Tkinter
Pillow
ORB Feature Detection
BFMatcher
Homography

Project Structure
```text
pattern-matching-system/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── login.py
│   ├── developer_ui.py
│   └── customer_ui.py
│
├── assets/
│   └── Saatvik_Solutions_Logo.png
│
├── models/
│   ├── master_pattern.png
│   ├── descriptors.npy
│   ├── keypoints.npy
│   ├── pattern_config.json
│   └── training_info.json
│
├── test_images/
│   └── sample inspection images
│
└── docs/
    └── project documentation
```
Installation
1. Clone the repository
git clone https://github.com/YOUR_USERNAME/pattern-matching-system.git
cd pattern-matching-system
2. Create a virtual environment
python -m venv .venv
3. Activate the environment
Windows
.venv\Scripts\activate
Linux / macOS
source .venv/bin/activate
4. Install dependencies
pip install -r requirements.txt
Running the Application

Start the login page:

python src/login.py

After launching:

Select Developer or Customer.
Enter the corresponding credentials.
Developer users can configure and train the pattern.
Customer users can perform image inspection.
Developer Workflow
Login as Developer.
Load the master image.
Select the required ROI.
Adjust the ROI if required.
Select an image preprocessing filter.
Preview the filtered image.
Train the pattern.
Configure matching parameters.
Save the configuration.
Open the Customer page for inspection.
Customer Workflow
Login as Customer.
Load a test image or select a test-image folder.
Set the expected number of objects.
Run inspection.
View the detected object count.
View the OK / NG result.
For multiple images, use Run Continuously.
Press STOP when required.
View the total samples tested and total objects detected.
Object Counting

The system compares the detected object count against the expected count.

Example:

Expected Count: 5
Detected Count: 5

RESULT: OK

If the detected count does not match:

Expected Count: 5
Detected Count: 4

RESULT: NG
Image Filters

Filters are used as a preprocessing stage before feature extraction.

For example:
```text

Original Image
      ↓
Gaussian Blur
      ↓
ORB Feature Extraction
      ↓
Pattern Matching
      ↓
Object Detection

Only the selected primary filter is applied to maintain a controlled preprocessing pipeline.
```
Testing

The test_images directory contains sample images that can be used to test:

Single-image inspection
Object counting
Folder inspection
Continuous inspection
Rotated objects
Image variations
Different object quantities

For production validation, real images captured from the intended inspection environment should be used.

Configuration

The Developer interface stores pattern and matching configuration information for use by the Customer interface.

Typical generated model/configuration files include:

master_pattern.png
descriptors.npy
keypoints.npy
pattern_config.json
training_info.json

These files allow the trained pattern and preprocessing/matching settings to be reused during Customer inspection.

Requirements

The project requires:

Python 3.x
OpenCV
NumPy
Pillow
Tkinter

Install the Python packages using:

pip install -r requirements.txt
Future Improvements

Possible future improvements include:

Camera/live video inspection
PLC integration
Industrial camera support
Inspection result logging
Database integration
Production statistics dashboard
Multiple pattern support
Advanced image preprocessing
Automatic report generation
Hardware-triggered inspection
Project Purpose

The system is designed as a machine vision inspection solution that reduces manual inspection effort by automatically detecting, matching, and counting objects in images and providing an inspection result based on predefined criteria.

License

This project is developed for academic/internship project purposes.
