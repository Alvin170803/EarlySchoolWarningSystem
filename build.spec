# ============================================================
#   build.spec — PyInstaller specification file
#
#   This file tells PyInstaller exactly how to bundle
#   the Early Warning System into a single Windows .exe
#
#   HOW TO BUILD (run this on your Windows machine):
#     pip install pyinstaller
#     pyinstaller build.spec
#
#   OUTPUT:
#     dist/EarlyWarningSystem/EarlyWarningSystem.exe
#     (plus all supporting files in the same folder)
#
#   The entire dist/EarlyWarningSystem/ folder is what
#   you copy onto the USB drive.
# ============================================================

import os

# Path to the folder containing app.py and all assets
HERE = os.path.dirname(os.path.abspath(SPEC))

# Data files to bundle alongside the executable.
# Format: (source_path, destination_folder_inside_bundle)
# The pkl files and treelite model must sit next to the exe
# so preprocess.py can find them with load_preprocessing_objects(".")

datas = [

    (r'C:\Users\HP\AppData\Local\Programs\Python\Python311\Lib\site-packages\treelite\VERSION', 'treelite'),
    (r'C:\Users\HP\AppData\Local\Programs\Python\Python311\Lib\site-packages\treelite\*', 'treelite'),
    # Treelite compiled model
    (os.path.join(HERE, 'exam_score_predictor.treelite'), '.'),

    # Preprocessing pkl files
    # (copy your 3 pkl files into the same folder as build.spec
    #  before running pyinstaller)
    (os.path.join(HERE, 'distraction_pca_scaler.pkl'), '.'),
    (os.path.join(HERE, 'distraction_pca.pkl'),        '.'),
    (os.path.join(HERE, 'label_encoders.pkl'),         '.'),

    # CSV template for teachers
    (os.path.join(HERE, 'student_template.csv'),       '.'),
]

a = Analysis(
    ['app.py'],
    pathex=[HERE],
    binaries=[(r'C:\Users\HP\AppData\Local\Programs\Python\Python311\Lib\site-packages\treelite\lib\treelite.dll','treelite/lib')],
    datas=datas,
    hiddenimports=[
        # Treelite runtime — must be explicitly listed
        'treelite.frontend',
        'treelite.util',
        'treelite.model',
        'treelite.model_builder',
        'treelite.path_config',
        'treelite',
        'treelite.gtil',
        'treelite.core',
        'treelite_runtime',

        # Scikit-learn components used in preprocess.py
        'sklearn.preprocessing._label',
        'sklearn.decomposition._pca',
        'sklearn.preprocessing._data',
        'sklearn.utils.validation',

        # Numpy and scipy internals treelite depends on
        'numpy',
        'numpy.core._multiarray_umath',
        'scipy',
        'scipy.special._cython_special',

        # Pandas
        'pandas',
        'pandas._libs.tslibs.np_datetime',
        'pandas._libs.tslibs.nattype',
        'pandas._libs.tslibs.timedeltas',

        # Tkinter (usually auto-detected but listed for safety)
        'tkinter',
        'tkinter.ttk',
        'tkinter.filedialog',
        'tkinter.messagebox',
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        # Exclude heavy packages not needed at runtime
        'matplotlib',
        'IPython',
        'jupyter',
        'notebook',
        'xgboost',      # Model already compiled into .treelite
        'lightgbm',
        'torch',
        'tensorflow',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=None)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='EarlyWarningSystem',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,          # Compress the exe to save USB space
    console=False,     # No black terminal window — GUI only
    icon=None,         # Add a .ico file path here if you have one
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='EarlyWarningSystem',
)
