================================================================
  EDUCATIONAL EARLY WARNING SYSTEM
  Offline Desktop Application — Installation Guide
  Version 1.0
================================================================

WHAT THIS IS
------------
This software predicts student exam scores and flags students
who may have learning difficulties or dropout risk — entirely
offline. No internet connection is ever required.
No student data ever leaves the school computer.


CONTENTS OF THIS USB DRIVE
---------------------------
EarlyWarningSystem/
  EarlyWarningSystem.exe       ← Double-click to launch
  exam_score_predictor.treelite← The trained AI model
  distraction_pca_scaler.pkl   ← Preprocessing file (do not delete)
  distraction_pca.pkl          ← Preprocessing file (do not delete)
  label_encoders.pkl           ← Preprocessing file (do not delete)
  student_template.csv         ← CSV template for teacher data entry
  database.py                  ← Local session storage module
  README.txt                   ← This file


SYSTEM REQUIREMENTS
-------------------
  Operating System : Windows 10 or Windows 11
  RAM              : Minimum 2 GB (4 GB recommended)
  Storage          : 500 MB free space for the application
  Python           : NOT required — everything is bundled inside
  Internet         : NOT required — runs fully offline


INSTALLATION — STEP BY STEP
----------------------------
Step 1: Plug the USB drive into the school computer.

Step 2: Copy the entire EarlyWarningSystem/ folder from the USB
        drive onto the computer's Desktop or Documents folder.
        Do NOT run the application directly from the USB drive
        (it will be slower).

Step 3: Open the copied EarlyWarningSystem/ folder and
        double-click EarlyWarningSystem.exe to launch.

Step 4: The application will open. The status bar at the bottom
        will show "Model loaded" when it is ready (takes
        2-5 seconds on first launch).

That is all. No installation wizard, no admin password needed.


HOW TO USE — BATCH CSV UPLOAD
------------------------------
1. Prepare your student data in a CSV file.
   Use student_template.csv as the column reference.
   All column names must match exactly.

2. Click "Upload Student CSV" and select your file.

3. Click "Run Predictions".

4. The dashboard shows each student's:
   - Predicted exam score (out of 100)
   - LD Risk category (colour coded)
   - Distraction level
   - Attendance percentage
   - Plain-English reasoning for any flags

5. Use the Filter buttons to view only High LD Risk students.
   Use Prev / Next to page through results (500 per page).

6. Click "Export Results CSV" to save the full report locally.


HOW TO USE — MANUAL STUDENT ENTRY
-----------------------------------
1. Click the "Manual Student Entry" tab.

2. Fill in the student's details using the form.
   All categorical fields are dropdowns — only valid options
   can be selected, preventing data entry errors.

3. Click "Predict This Student".

4. The result card shows the prediction immediately.


CSV COLUMN GUIDE
----------------
All columns below are required in the uploaded CSV.

COLUMN NAME                    | TYPE    | VALID RANGE / OPTIONS
-------------------------------|---------|--------------------------------
student_id                     | text    | Any unique identifier
previous_gpa                   | number  | 0.0 to 4.0
attendance_percentage          | number  | 0 to 100
study_hours_per_day            | number  | 0 to 24
social_media_hours             | number  | 0 to 24
netflix_hours                  | number  | 0 to 24
screen_time                    | number  | 0 to 24
sleep_hours                    | number  | 0 to 24
time_management_score          | number  | 0 to 10
motivation_level               | number  | 1 to 10
exam_anxiety_score             | number  | 0 to 10
mental_health_rating           | number  | 1 to 10
stress_level                   | number  | 0 to 10
parental_support_level         | number  | 1 to 10
exercise_frequency             | number  | 0 to 7 (days per week)
social_activity                | number  | 0 to 10
age                            | number  | 15 to 40
gender                         | text    | Female / Male
diet_quality                   | text    | Fair / Good / Poor
extracurricular_participation  | text    | Yes / No
part_time_job                  | text    | Yes / No
access_to_tutoring             | text    | Yes / No
family_income_range            | text    | High / Low / Medium
internet_quality               | text    | High / Low / Medium
parental_education_level       | text    | Bachelor / High School /
                               |         | Master / PhD / Some College
learning_style                 | text    | Auditory / Kinesthetic /
                               |         | Reading / Visual
study_environment              | text    | Co-Learning Group / Home /
                               |         | Library / Online


UNDERSTANDING THE RESULTS
--------------------------
PREDICTED SCORE
  The model's estimate of what the student will score in their
  exam, expressed as a mark out of 100.

LD RISK CATEGORIES
  High LD Risk     (RED)    — Student studies hard but scores low.
                             This effort-outcome mismatch is a
                             signal of possible learning difficulty.
                             Recommend: specialist assessment.

  General At-Risk  (AMBER)  — Student scores low with low effort.
                             Likely motivational or engagement issue.
                             Recommend: counselling / welfare check.

  Stable           (GREEN)  — Student performing adequately.
                             Recommend: continue monitoring.

DISTRACTION LEVEL
  Based on combined social media and Netflix usage relative to
  the rest of the cohort. Low / Moderate / High.

REASONING
  Plain-English explanation of every flag raised for that student.


TROUBLESHOOTING
---------------
Problem : Application does not open / crashes on launch
Solution: Make sure ALL files from the EarlyWarningSystem/ folder
          are in the same folder as EarlyWarningSystem.exe.
          Do not move or rename any .pkl or .treelite files.

Problem : "Model file not found" error on startup
Solution: The exam_score_predictor.treelite file is missing.
          Copy it back from the USB drive.

Problem : CSV upload fails with "missing columns" error
Solution: Open your CSV and compare column names against the
          CSV Column Guide above. Column names are case-sensitive.

Problem : Predictions seem wrong for all students
Solution: Check that the .pkl files have not been replaced with
          different versions. All three pkl files must match the
          version of the .treelite model.

Problem : Application is slow on first launch
Solution: This is normal — Windows scans new executables on first
          run. Subsequent launches will be faster.


PRIVACY & DATA SECURITY
------------------------
- No internet connection is used at any point.
- No student data is transmitted outside the computer.
- All prediction results are stored locally in sessions.db
  in the application folder.
- To remove all stored data, delete sessions.db.
  The application will create a fresh one on next launch.
- The model makes predictions but does NOT store raw student
  input data — only the prediction results are saved.


SUPPORT
-------
This software was developed by:
  Ainebyona Alvin Police
  Department of Computer Science, COCIS
  Makerere University
  ainebyona.alvinpolice@students.mak.ac.ug

================================================================
  EDUCATIONAL EARLY WARNING SYSTEM  |  Version 1.0
  Makerere University — Department of Computer Science
================================================================
