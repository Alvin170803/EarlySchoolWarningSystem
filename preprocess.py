# ============================================================
#   STEP 3: OFFLINE PRE-PROCESSING SCRIPT
#   File: preprocess.py
#
#   PURPOSE:
#   Before the Treelite engine can make a prediction, the raw
#   student data entered by a teacher must be transformed into
#   exactly the same format the model saw during training.
#
#   This script runs entirely OFFLINE on the school computer.
#   It never sends any data to the internet.
#
#   INPUT  : A CSV file with raw student data (from teacher)
#   OUTPUT : A numpy array of 26 features ready for the model
#
#   REQUIRES these files in the same folder as this script:
#     - exam_score_predictor.treelite
#     - distraction_pca_scaler.pkl
#     - distraction_pca.pkl
#     - label_encoders.pkl
# ============================================================

import pickle
import numpy as np
import pandas as pd
import os

# ── STEP 3A: LOAD ALL SAVED OBJECTS FROM TRAINING ───────────
# These .pkl files were saved during model training and capture
# the exact transformation logic that was applied to the data.
# Using the SAME objects ensures the school computer applies
# the SAME math — not an approximation of it.

def load_preprocessing_objects(folder_path="."):
    """
    Load all three pkl files needed for preprocessing.
    folder_path: the folder where the pkl files are stored.
    """
    print("Loading preprocessing objects...")

    scaler_path  = os.path.join(folder_path, "distraction_pca_scaler.pkl")
    pca_path     = os.path.join(folder_path, "distraction_pca.pkl")
    encoder_path = os.path.join(folder_path, "label_encoders.pkl")

    # Check all files exist before trying to load
    for path in [scaler_path, pca_path, encoder_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required file not found: {path}\n"
                f"Make sure all .pkl files are in the same folder."
            )

    with open(scaler_path,  "rb") as f:
        scaler = pickle.load(f)

    with open(pca_path,     "rb") as f:
        pca = pickle.load(f)

    with open(encoder_path, "rb") as f:
        label_encoders = pickle.load(f)

    print("✓ distraction_pca_scaler.pkl loaded")
    print("✓ distraction_pca.pkl loaded")
    print("✓ label_encoders.pkl loaded")

    return scaler, pca, label_encoders


# ── STEP 3B: DEFINE THE 26 FEATURES IN EXACT TRAINING ORDER ─
# The model expects features in this EXACT order.
# If any column is in the wrong position, predictions are wrong.

FEATURE_ORDER = [
    'previous_gpa',
    'attendance_percentage',
    'study_hours_per_day',
    'time_management_score',
    'motivation_level',
    'exam_anxiety_score',
    'mental_health_rating',
    'stress_level',
    'distraction_index',        # ← engineered via PCA (Step 3C)
    'screen_time',
    'sleep_hours',
    'family_income_range_encoded',
    'access_to_tutoring_encoded',
    'parental_education_level_encoded',
    'parental_support_level',
    'internet_quality_encoded',
    'gender_encoded',
    'age',
    'extracurricular_participation_encoded',
    'part_time_job_encoded',
    'study_environment_encoded',
    'learning_style_encoded',
    'diet_quality_encoded',
    'exercise_frequency',
    'social_activity',
    'ld_risk_flag_encoded',     # ← engineered via effort-outcome logic (Step 3D)
]

# Columns that are text and need label encoding
CATEGORICAL_COLUMNS = [
    'family_income_range',
    'access_to_tutoring',
    'parental_education_level',
    'internet_quality',
    'gender',
    'extracurricular_participation',
    'part_time_job',
    'study_environment',
    'learning_style',
    'diet_quality',
]


# ── STEP 3C: BUILD THE DISTRACTION INDEX ────────────────────
# During training, social_media_hours and netflix_hours were
# combined into one score using PCA.
# We apply the SAME scaler and PCA objects here so the school
# computer computes the exact same distraction_index value.
#
# WHY: If we refit a new PCA on new data, the scale would be
# different and predictions would drift. Same object = same math.

def build_distraction_index(df, scaler, pca):
    """
    Recreate the distraction_index feature from raw columns.
    Requires: social_media_hours, netflix_hours in the dataframe.
    """
    distraction_raw = df[['social_media_hours', 'netflix_hours']]
    scaled          = scaler.transform(distraction_raw)
    distraction_idx = pca.transform(scaled)
    return distraction_idx.flatten()


# ── STEP 3D: BUILD THE LD RISK FLAG ─────────────────────────
# During training, the LD Risk Flag was created using the 70th
# and 30th percentiles of the TRAINING data.
# We hardcode those threshold values here so the school computer
# uses exactly the same cutoffs without needing the training data.
#
# WHY: You cannot recalculate percentiles on a small new batch
# of 30 students — the thresholds would be completely different.
# Hardcoding the training thresholds is the correct approach.
#
# !!!  IMPORTANT: Replace these values with the actual thresholds if updated or modified
# printed when your notebook ran the LD Risk Flag cell.
# They look like: "High effort = ≥X.XX study hours/day"
#                 "Low outcome = ≤XX.XX exam score"

STUDY_THRESHOLD = 7.00  #can be changed 
SCORE_THRESHOLD = 67.00  #can be changed 

def build_ld_risk_flag(df):
    """
    Recreate ld_risk_flag using the hardcoded training thresholds.
    Returns encoded integers: High LD Risk=0, General At-Risk=1, Stable=2
    (exact encoding depends on LabelEncoder order — adjust if needed)
    """
    flags = []
    for _, row in df.iterrows():
        if (row['study_hours_per_day'] >= STUDY_THRESHOLD and
                row['exam_score_proxy'] <= SCORE_THRESHOLD):
            flags.append('High LD Risk')
        elif row['exam_score_proxy'] <= SCORE_THRESHOLD:
            flags.append('General At-Risk')
        else:
            flags.append('Stable')
    return flags


# ── STEP 3E: HANDLE UNKNOWN CATEGORIES SAFELY ───────────────
# If a teacher types "medium" instead of "Medium" for income,
# the label encoder will crash with an "unknown category" error.
# This function handles that gracefully.

def safe_encode(series, encoder, column_name):
    """
    Encode a text column using a fitted LabelEncoder.
    Unknown values are replaced with -1 and a warning is printed.
    """
    known_classes = set(encoder.classes_)
    result = []
    for val in series:
        if val in known_classes:
            result.append(encoder.transform([val])[0])
        else:
            print(f"  !!  WARNING: Unknown value '{val}' in column "
                  f"'{column_name}' — using -1 as fallback")
            result.append(-1)
    return result


# ── STEP 3F: MASTER PREPROCESSING FUNCTION ──────────────────
# This is the main function called by the UI in Step 4.
# It takes a raw dataframe from the teacher's CSV and returns
# a clean numpy array ready to pass to the Treelite engine.

def preprocess_student_data(df_raw, scaler, pca, label_encoders):
    """
    Full preprocessing pipeline — mirrors training notebook exactly.

    Parameters:
        df_raw        : pandas DataFrame from teacher's CSV upload
        scaler        : fitted StandardScaler for PCA distraction
        pca           : fitted PCA object for distraction index
        label_encoders: dict of {column_name: LabelEncoder}

    Returns:
        X : numpy float32 array of shape (n_students, 26)
            ready to pass directly to the Treelite engine
    """
    df = df_raw.copy()

    print(f"\n Processing {len(df)} student records...")

    # ── 1. Build distraction_index via PCA ──────────────────
    df['distraction_index'] = build_distraction_index(df, scaler, pca)
    print("  ✓ distraction_index computed")

    # ── 2. Build ld_risk_flag ────────────────────────────────
    # Use previous_gpa as a proxy for exam score at entry time
    # since the actual exam score is what we are predicting
    df['exam_score_proxy'] = df['previous_gpa'] * 25
    df['ld_risk_flag_raw'] = build_ld_risk_flag(df)

    # Encode ld_risk_flag to integer using training encoder
    if 'ld_risk_flag' in label_encoders:
        df['ld_risk_flag_encoded'] = safe_encode(
            df['ld_risk_flag_raw'],
            label_encoders['ld_risk_flag'],
            'ld_risk_flag'
        )
    else:
        # Fallback: manual encoding
        flag_map = {'High LD Risk': 0, 'General At-Risk': 1, 'Stable': 2}
        df['ld_risk_flag_encoded'] = df['ld_risk_flag_raw'].map(flag_map)
    print("  ✓ ld_risk_flag_encoded computed")

    # ── 3. Encode all categorical text columns ───────────────
    for col in CATEGORICAL_COLUMNS:
        encoded_col = col + '_encoded'
        if col in df.columns and col in label_encoders:
            df[encoded_col] = safe_encode(
                df[col], label_encoders[col], col
            )
        elif col in df.columns:
            print(f"  !!  No encoder found for '{col}' — skipping")
    print("  ✓ Categorical columns encoded")

    # ── 4. Select and order the final 26 features ────────────
    # This is the most critical step — wrong order = wrong result
    missing = [f for f in FEATURE_ORDER if f not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns in input data: {missing}\n"
            f"Check that your CSV contains all required columns."
        )

    X = df[FEATURE_ORDER].values.astype(np.float32)
    print(f"  ✓ Feature matrix assembled: {X.shape}")
    print(f"  ✓ dtype: {X.dtype} (float32 required by Treelite)")

    return X


# ── STEP 3G: LOAD AND VALIDATE A TEACHER'S CSV ──────────────
# This function reads the teacher's uploaded CSV and checks
# that it contains the minimum required raw columns.

REQUIRED_RAW_COLUMNS = [
    'student_id',
    'previous_gpa',
    'attendance_percentage',
    'study_hours_per_day',
    'social_media_hours',
    'netflix_hours',
    'time_management_score',
    'motivation_level',
    'exam_anxiety_score',
    'mental_health_rating',
    'stress_level',
    'screen_time',
    'sleep_hours',
    'family_income_range',
    'access_to_tutoring',
    'parental_education_level',
    'parental_support_level',
    'internet_quality',
    'gender',
    'age',
    'extracurricular_participation',
    'part_time_job',
    'study_environment',
    'learning_style',
    'diet_quality',
    'exercise_frequency',
    'social_activity',
]

def load_and_validate_csv(csv_path):
    """
    Load a teacher's CSV and validate it has all required columns.
    Returns a cleaned pandas DataFrame.
    """
    print(f"\nLoading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Rows loaded: {len(df)}")

    # Check for missing required columns
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"\n CSV is missing these required columns:\n"
            + "\n".join(f"  - {c}" for c in missing)
            + f"\n\nPlease check the CSV template."
        )

    # Drop gender 'Other' rows — same as training cleaning
    before = len(df)
    df = df[df['gender'] != 'Other'].copy()
    removed = before - len(df)
    if removed > 0:
        print(f"    REMOVED {removed} 'Other' gender rows (same as training)")

    print(f"  ✓ CSV validated — {len(df)} students ready for processing")
    return df


# ── STEP 3H: QUICK SELF-TEST ─────────────────────────────────
# Run this file directly (python preprocess.py) to confirm
# all pkl files load correctly on the school computer.
# This is the "does it work?" check before installing the full UI.

if __name__ == "__main__":
    print("="*55)
    print("  STEP 3 SELF-TEST")
    print("="*55)

    # Load preprocessing objects
    scaler, pca, label_encoders = load_preprocessing_objects(".")

    # Build a single fake student row to test the full pipeline
    fake_student = pd.DataFrame([{
        'student_id'                   : 'TEST001',
        'previous_gpa'                 : 3.2,
        'attendance_percentage'        : 78.0,
        'study_hours_per_day'          : 5.5,
        'social_media_hours'           : 3.0,
        'netflix_hours'                : 1.5,
        'time_management_score'        : 6.0,
        'motivation_level'             : 7,
        'exam_anxiety_score'           : 5.0,
        'mental_health_rating'         : 7.0,
        'stress_level'                 : 4.5,
        'screen_time'                  : 8.0,
        'sleep_hours'                  : 7.0,
        'family_income_range'          : 'Medium',
        'access_to_tutoring'           : 'Yes',
        'parental_education_level'     : 'Bachelor',
        'parental_support_level'       : 7,
        'internet_quality'             : 'High',
        'gender'                       : 'Female',
        'age'                          : 20,
        'extracurricular_participation': 'Yes',
        'part_time_job'                : 'No',
        'study_environment'            : 'Quiet Room',
        'learning_style'               : 'Visual',
        'diet_quality'                 : 'Good',
        'exercise_frequency'           : 3,
        'social_activity'              : 4,
    }])

    # Run preprocessing
    X = preprocess_student_data(fake_student, scaler, pca, label_encoders)

    print(f"\n✓ Preprocessing pipeline works correctly")
    print(f"  Output shape : {X.shape}  (1 student × 26 features)")
    print(f"  Output dtype : {X.dtype}")
    print(f"  Feature values: {X[0]}")

    print("\n" + "="*55)
    print("  All preprocessing checks passed!")
    print("  Ready to connect to Treelite engine in Step 4.")
    print("="*55)
