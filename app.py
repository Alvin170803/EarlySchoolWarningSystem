#   STEP 4 : ZERO-CONNECTIVITY DESKTOP UI
#   ALL FILES MUST BE IN THE SAME FOLDER:
#     app.py  preprocess.py  exam_score_predictor.treelite
#     distraction_pca_scaler.pkl  distraction_pca.pkl  label_encoders.pkl
# ============================================================

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading, os, pickle
import numpy as np
import pandas as pd

from preprocess import (
    load_preprocessing_objects,
    preprocess_student_data,
    load_and_validate_csv,
    FEATURE_ORDER,
    STUDY_THRESHOLD,
    SCORE_THRESHOLD,
)

# Colours
BG_MAIN       = "#F4F6FB"
BG_CARD       = "#FFFFFF"
BG_HEADER     = "#1A2E4A"
BG_BTN        = "#1D6FA4"
TXT_MAIN      = "#1A1A2E"
TXT_LIGHT     = "#FFFFFF"
TXT_MUTED     = "#64748B"
COL_HIGH      = "#DC2626";  COL_HIGH_BG   = "#FEE2E2"
COL_ATRISK    = "#D97706";  COL_ATRISK_BG = "#FEF3C7"
COL_STABLE    = "#16A34A";  COL_STABLE_BG = "#DCFCE7"
FONT_TITLE    = ("Segoe UI", 18, "bold")
FONT_HEAD     = ("Segoe UI", 12, "bold")
FONT_BODY     = ("Segoe UI", 10)
FONT_SMALL    = ("Segoe UI", 9)
MAX_TABLE_ROWS = 500

# Dropdown options — exact values from training encoders
DROPDOWN_OPTIONS = {
    'gender'                       : ['Female', 'Male'],
    'diet_quality'                 : ['Fair', 'Good', 'Poor'],
    'extracurricular_participation': ['No', 'Yes'],
    'part_time_job'                : ['No', 'Yes'],
    'access_to_tutoring'           : ['No', 'Yes'],
    'family_income_range'          : ['High', 'Low', 'Medium'],
    'internet_quality'             : ['High', 'Low', 'Medium'],
    'parental_education_level'     : ['Bachelor','High School','Master','PhD','Some College'],
    'learning_style'               : ['Auditory','Kinesthetic','Reading','Visual'],
    'study_environment'            : ['Co-Learning Group','Home','Library','Online'],
}

NUMERIC_FIELDS = [
    ('previous_gpa',          'Previous GPA',          '0-4',   0.0,  4.0),
    ('attendance_percentage', 'Attendance %',           '0-100', 0.0,100.0),
    ('study_hours_per_day',   'Study Hours/Day',        '0-24',  0.0, 24.0),
    ('social_media_hours',    'Social Media Hours/Day', '0-24',  0.0, 24.0),
    ('netflix_hours',         'Netflix Hours/Day',      '0-24',  0.0, 24.0),
    ('screen_time',           'Screen Time Hours/Day',  '0-24',  0.0, 24.0),
    ('sleep_hours',           'Sleep Hours/Night',      '0-24',  0.0, 24.0),
    ('time_management_score', 'Time Management Score',  '0-10',  0.0, 10.0),
    ('motivation_level',      'Motivation Level',       '1-10',  1.0, 10.0),
    ('exam_anxiety_score',    'Exam Anxiety Score',     '0-10',  0.0, 10.0),
    ('mental_health_rating',  'Mental Health Rating',   '1-10',  1.0, 10.0),
    ('stress_level',          'Stress Level',           '0-10',  0.0, 10.0),
    ('parental_support_level','Parental Support Level', '1-10',  1.0, 10.0),
    ('exercise_frequency',    'Exercise Days/Week',     '0-7',   0.0,  7.0),
    ('social_activity',       'Social Activity Score',  '0-10',  0.0, 10.0),
    ('age',                   'Age',                    '15-40',15.0, 40.0),
]

# ── Helpers ───────────────────────────────────────────────────

def interpret_distraction(v):
    if v < -1.0:   return "Low",      COL_STABLE
    elif v <= 1.0: return "Moderate", COL_ATRISK
    else:          return "High",     COL_HIGH

def interpret_ld_flag(enc, label_encoders):
    try:
        if 'ld_risk_flag' in label_encoders:
            return label_encoders['ld_risk_flag'].inverse_transform([int(enc)])[0]
        return {0:'High LD Risk',1:'General At-Risk',2:'Stable'}.get(int(enc),'Unknown')
    except Exception:
        return 'Unknown'

def build_reasoning(row, score, ld_label, dist_label):
    r = []
    if ld_label == 'High LD Risk':
        r.append(f"Effort-Outcome Mismatch: studies {row.get('study_hours_per_day','?')}h/day but predicted score is {score:.1f}")
    elif ld_label == 'General At-Risk':
        r.append("Low outcome + low effort — engagement support needed")
    if dist_label == "High":
        r.append("High distraction — social media/Netflix above average")
    try:
        if float(row.get('attendance_percentage', 100)) < 70:
            r.append(f"Low attendance ({row['attendance_percentage']}%)")
    except Exception: pass
    try:
        if float(row.get('exam_anxiety_score', 0)) >= 8:
            r.append(f"High exam anxiety ({row['exam_anxiety_score']}) — counselling recommended")
    except Exception: pass
    return "  |  ".join(r) if r else "No critical flags — continue monitoring"

def run_single_prediction(row_dict, scaler, pca, label_enc, tl_model):
    import treelite.gtil
    df_s = pd.DataFrame([row_dict])
    X    = preprocess_student_data(df_s, scaler, pca, label_enc)
    raw  = treelite.gtil.predict(tl_model, X)
    score       = float(raw.flatten()[0])
    ld_label    = interpret_ld_flag(X[0][25], label_enc)
    dist_label, _ = interpret_distraction(float(X[0][8]))
    reasoning   = build_reasoning(row_dict, score, ld_label, dist_label)
    return score, ld_label, dist_label, reasoning

# ── Main App ──────────────────────────────────────────────────

class EarlyWarningApp:
    def __init__(self, root):
        self.root       = root
        self.root.title("Educational Early Warning System — Offline Edition")
        self.root.geometry("1150x740")
        self.root.configure(bg=BG_MAIN)
        self.root.resizable(True, True)
        self.df_raw = self.df_results = None
        self.scaler = self.pca = self.label_enc = self.tl_model = None
        self._build_ui()
        self._load_model_and_encoders()

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg=BG_HEADER, height=58)
        hdr.pack(fill="x"); hdr.pack_propagate(False)
        tk.Label(hdr, text="Educational Early Warning System",
                 font=FONT_TITLE, bg=BG_HEADER, fg=TXT_LIGHT).pack(side="left", padx=20, pady=10)
        tk.Label(hdr, text="OFFLINE  \u00b7  Privacy by Design  \u00b7  No Internet",
                 font=FONT_SMALL, bg=BG_HEADER, fg="#94A3B8").pack(side="right", padx=20)
        # Status bar
        self.status_var = tk.StringVar(value="Loading model...")
        sb = tk.Frame(self.root, bg="#E2E8F0", height=26)
        sb.pack(fill="x", side="bottom"); sb.pack_propagate(False)
        tk.Label(sb, textvariable=self.status_var, font=FONT_SMALL, bg="#E2E8F0", fg=TXT_MUTED).pack(side="left", padx=10, pady=3)
        # Notebook
        body = tk.Frame(self.root, bg=BG_MAIN)
        body.pack(fill="both", expand=True, padx=10, pady=8)
        sty = ttk.Style(); sty.theme_use("clam")
        sty.configure("TNotebook", background=BG_MAIN, borderwidth=0)
        sty.configure("TNotebook.Tab", font=("Segoe UI",10,"bold"), padding=[14,6], background="#D1D5DB", foreground=TXT_MAIN)
        sty.map("TNotebook.Tab", background=[("selected",BG_HEADER)], foreground=[("selected",TXT_LIGHT)])
        self.nb = ttk.Notebook(body)
        self.nb.pack(fill="both", expand=True)
        t1 = tk.Frame(self.nb, bg=BG_MAIN); self.nb.add(t1, text="  Batch CSV Upload  ")
        t2 = tk.Frame(self.nb, bg=BG_MAIN); self.nb.add(t2, text="  Manual Student Entry  ")
        self._build_batch_tab(t1)
        self._build_manual_tab(t2)

    # ── Batch Tab ─────────────────────────────────────────────

    def _build_batch_tab(self, parent):
        # Scrollable left panel
        outer = tk.Frame(parent, bg=BG_CARD, width=270)
        outer.pack(side="left", fill="y", padx=(0,10))
        outer.pack_propagate(False)
        lp_cv  = tk.Canvas(outer, bg=BG_CARD, highlightthickness=0, width=268)
        lp_sb  = ttk.Scrollbar(outer, orient="vertical", command=lp_cv.yview)
        lp_cv.configure(yscrollcommand=lp_sb.set)
        lp_sb.pack(side="right", fill="y")
        lp_cv.pack(side="left", fill="both", expand=True)
        lp_inner = tk.Frame(lp_cv, bg=BG_CARD)
        lp_cv.create_window((0,0), window=lp_inner, anchor="nw")
        lp_inner.bind("<Configure>", lambda e: lp_cv.configure(scrollregion=lp_cv.bbox("all")))
        lp_cv.bind_all("<MouseWheel>", lambda e: lp_cv.yview_scroll(int(-1*(e.delta/120)),"units"))
        self._build_left_content(lp_inner)
        # Right dashboard
        right = tk.Frame(parent, bg=BG_MAIN)
        right.pack(side="left", fill="both", expand=True)
        self._build_dashboard(right)

    def _build_left_content(self, p):
        pad = {"padx":14}
        tk.Label(p, text="Batch Controls", font=FONT_HEAD, bg=BG_CARD, fg=TXT_MAIN).pack(anchor="w", pady=(14,4), **pad)
        tk.Label(p, text="Upload a CSV of student records.\nAll processing is offline.\nNo data leaves this computer.",
                 font=FONT_SMALL, bg=BG_CARD, fg=TXT_MUTED, justify="left", wraplength=230).pack(anchor="w", pady=(0,10), **pad)
        self.btn_upload  = self._lbtn(p, "Upload Student CSV", BG_BTN, self._upload_csv)
        self.btn_predict = self._lbtn(p, "Run Predictions", "#15803D", self._run_predictions_threaded)
        self.btn_export  = self._lbtn(p, "Export Results CSV", "#6B21A8", self._export_results, state="disabled")
        self._div(p)
        tk.Label(p, text="Summary", font=FONT_HEAD, bg=BG_CARD, fg=TXT_MAIN).pack(anchor="w", pady=(0,4), **pad)
        self.lbl_total     = self._stat(p,"Total students","—")
        self.lbl_high      = self._stat(p,"High LD Risk","—",COL_HIGH)
        self.lbl_atrisk    = self._stat(p,"General At-Risk","—",COL_ATRISK)
        self.lbl_stable    = self._stat(p,"Stable","—",COL_STABLE)
        self.lbl_avg_score = self._stat(p,"Avg predicted score","—")
        self.lbl_showing   = self._stat(p,"Showing rows","—")

        # Pagination controls
        self.current_page  = 0
        pg_frame = tk.Frame(p, bg=BG_CARD)
        pg_frame.pack(fill="x", padx=14, pady=4)
        self.btn_prev = tk.Button(pg_frame, text="\u25c4 Prev",
            font=FONT_SMALL, bg="#374151", fg=TXT_LIGHT,
            relief="flat", cursor="hand2", padx=8, pady=4,
            state="disabled", command=self._prev_page)
        self.btn_prev.pack(side="left")
        self.lbl_page = tk.Label(pg_frame, text="Page 1",
            font=FONT_SMALL, bg=BG_CARD, fg=TXT_MUTED)
        self.lbl_page.pack(side="left", padx=8)
        self.btn_next = tk.Button(pg_frame, text="Next \u25ba",
            font=FONT_SMALL, bg="#374151", fg=TXT_LIGHT,
            relief="flat", cursor="hand2", padx=8, pady=4,
            state="disabled", command=self._next_page)
        self.btn_next.pack(side="left")

        self._div(p)
        tk.Label(p, text="Filter by Risk", font=FONT_HEAD, bg=BG_CARD, fg=TXT_MAIN).pack(anchor="w", pady=(0,4), **pad)
        self.filter_var = tk.StringVar(value="All")
        for opt in ["All","High LD Risk","General At-Risk","Stable"]:
            tk.Radiobutton(p, text=opt, variable=self.filter_var, value=opt,
                           font=FONT_SMALL, bg=BG_CARD, fg=TXT_MAIN, activebackground=BG_CARD,
                           command=self._apply_filter).pack(anchor="w", padx=28, pady=2)
        self._div(p)
        self.lbl_model_info = tk.Label(p, text="Model: loading...", font=FONT_SMALL, bg=BG_CARD, fg=TXT_MUTED, justify="left", wraplength=230)
        self.lbl_model_info.pack(anchor="w", pady=4, **pad)
        tk.Frame(p, bg=BG_CARD, height=20).pack()

    def _build_dashboard(self, parent):
        tk.Label(parent, text="Student Risk Dashboard", font=FONT_HEAD, bg=BG_MAIN, fg=TXT_MAIN).pack(anchor="w", pady=(0,6))
        tf = tk.Frame(parent, bg=BG_MAIN); tf.pack(fill="both", expand=True)
        vsb = ttk.Scrollbar(tf, orient="vertical")
        hsb = ttk.Scrollbar(tf, orient="horizontal")
        vsb.pack(side="right", fill="y"); hsb.pack(side="bottom", fill="x")
        cols = ("student_id","predicted_score","ld_risk","distraction","attendance","reasoning")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", yscrollcommand=vsb.set, xscrollcommand=hsb.set, height=22)
        vsb.config(command=self.tree.yview); hsb.config(command=self.tree.xview)
        for c,(h,w) in {"student_id":("Student ID",100),"predicted_score":("Predicted Score",120),
                        "ld_risk":("LD Risk",130),"distraction":("Distraction",110),
                        "attendance":("Attendance %",95),"reasoning":("Reasoning",460)}.items():
            self.tree.heading(c, text=h, command=lambda x=c: self._sort_by(x))
            self.tree.column(c, width=w, minwidth=70, anchor="center")
        self.tree.column("reasoning", anchor="w")
        self.tree.tag_configure("High LD Risk",    background=COL_HIGH_BG,   foreground=COL_HIGH)
        self.tree.tag_configure("General At-Risk", background=COL_ATRISK_BG, foreground=COL_ATRISK)
        self.tree.tag_configure("Stable",          background=COL_STABLE_BG, foreground=COL_STABLE)
        self.tree.pack(fill="both", expand=True)
        sty = ttk.Style()
        sty.configure("Treeview.Heading", font=("Segoe UI",10,"bold"), background="#1A2E4A", foreground="white", relief="flat")
        sty.configure("Treeview", font=("Segoe UI",10), rowheight=28, background=BG_CARD, fieldbackground=BG_CARD)
        sty.map("Treeview", background=[("selected","#DBEAFE")], foreground=[("selected",TXT_MAIN)])
        self.placeholder = tk.Label(parent, text="Upload a CSV and click  Run Predictions  to begin.", font=FONT_BODY, bg=BG_MAIN, fg=TXT_MUTED)
        self.placeholder.pack(pady=16)

    # ── Manual Entry Tab ──────────────────────────────────────

    def _build_manual_tab(self, parent):
        cv = tk.Canvas(parent, bg=BG_MAIN, highlightthickness=0)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y"); cv.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(cv, bg=BG_MAIN)
        cv.create_window((0,0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.bind_all("<MouseWheel>", lambda e: cv.yview_scroll(int(-1*(e.delta/120)),"units"))

        tk.Label(inner, text="Manual Student Entry", font=FONT_HEAD, bg=BG_MAIN, fg=TXT_MAIN).grid(row=0, column=0, columnspan=4, sticky="w", padx=16, pady=(14,4))
        tk.Label(inner, text="Enter student details. Dropdowns show only valid options — no invalid values can be submitted.",
                 font=FONT_SMALL, bg=BG_MAIN, fg=TXT_MUTED, wraplength=700, justify="left").grid(row=1, column=0, columnspan=4, sticky="w", padx=16, pady=(0,12))
        tk.Label(inner, text="Student ID", font=FONT_SMALL, bg=BG_MAIN, fg=TXT_MUTED).grid(row=2, column=0, sticky="w", padx=16, pady=3)
        self.manual_id = tk.Entry(inner, font=FONT_BODY, width=20)
        self.manual_id.insert(0,"STU001")
        self.manual_id.grid(row=2, column=1, sticky="w", padx=8, pady=3)

        self.manual_vars = {}

        tk.Label(inner, text="\u2500\u2500 Numeric Fields \u2500\u2500", font=FONT_SMALL, bg=BG_MAIN, fg=TXT_MUTED).grid(row=3, column=0, columnspan=4, sticky="w", padx=16, pady=(10,2))
        for idx,(key,label,hint,lo,hi) in enumerate(NUMERIC_FIELDS):
            r = 4 + idx//2; c = (idx%2)*2
            tk.Label(inner, text=f"{label}  ({hint})", font=FONT_SMALL, bg=BG_MAIN, fg=TXT_MUTED, width=28, anchor="w").grid(row=r, column=c, sticky="w", padx=(16 if c==0 else 24,4), pady=3)
            var = tk.DoubleVar(value=round((lo+hi)/2,1))
            ttk.Spinbox(inner, from_=lo, to=hi, increment=0.1, textvariable=var, width=10, font=FONT_BODY).grid(row=r, column=c+1, sticky="w", padx=(4,20), pady=3)
            self.manual_vars[key] = var

        nr = 4 + (len(NUMERIC_FIELDS)+1)//2
        tk.Label(inner, text="\u2500\u2500 Categorical Fields  (only valid options shown) \u2500\u2500", font=FONT_SMALL, bg=BG_MAIN, fg=TXT_MUTED).grid(row=nr, column=0, columnspan=4, sticky="w", padx=16, pady=(12,2))
        for idx,(key,options) in enumerate(DROPDOWN_OPTIONS.items()):
            r = nr+1+idx//2; c = (idx%2)*2
            tk.Label(inner, text=key.replace("_"," ").title(), font=FONT_SMALL, bg=BG_MAIN, fg=TXT_MUTED, width=28, anchor="w").grid(row=r, column=c, sticky="w", padx=(16 if c==0 else 24,4), pady=3)
            var = tk.StringVar(value=options[0])
            ttk.Combobox(inner, textvariable=var, values=options, state="readonly", width=18, font=FONT_BODY).grid(row=r, column=c+1, sticky="w", padx=(4,20), pady=3)
            self.manual_vars[key] = var

        cr = nr+1+(len(DROPDOWN_OPTIONS)+1)//2
        self.btn_manual_predict = tk.Button(inner, text="  Predict This Student",
            font=("Segoe UI",11,"bold"), bg="#15803D", fg=TXT_LIGHT, relief="flat", cursor="hand2",
            padx=20, pady=10, state="disabled", command=self._predict_manual)
        self.btn_manual_predict.grid(row=cr, column=0, columnspan=4, padx=16, pady=(16,8), sticky="w")

        self.mrf = tk.Frame(inner, bg=BG_CARD); self.mrf.grid(row=cr+1, column=0, columnspan=4, padx=16, pady=(0,20), sticky="ew")
        self.mrf.grid_columnconfigure(0, weight=1)
        self.lbl_r_title = tk.Label(self.mrf, text="", font=FONT_HEAD, bg=BG_CARD, fg=TXT_MAIN)
        self.lbl_r_score = tk.Label(self.mrf, text="", font=("Segoe UI",26,"bold"), bg=BG_CARD, fg=TXT_MAIN)
        self.lbl_r_risk  = tk.Label(self.mrf, text="", font=("Segoe UI",14,"bold"), bg=BG_CARD, fg=TXT_MAIN)
        self.lbl_r_dist  = tk.Label(self.mrf, text="", font=FONT_BODY, bg=BG_CARD, fg=TXT_MUTED)
        self.lbl_r_rsn   = tk.Label(self.mrf, text="", font=FONT_SMALL, bg=BG_CARD, fg=TXT_MUTED, wraplength=680, justify="left")
        for l in (self.lbl_r_title,self.lbl_r_score,self.lbl_r_risk,self.lbl_r_dist,self.lbl_r_rsn):
            l.pack(anchor="w", padx=16, pady=2)
        tk.Frame(inner, bg=BG_MAIN, height=20).grid(row=cr+2, column=0)

    # ── Load Model ────────────────────────────────────────────

    def _load_model_and_encoders(self):
        def _load():
            try:
                import treelite, treelite.gtil
                self.scaler, self.pca, self.label_enc = load_preprocessing_objects(".")
                mp = "exam_score_predictor.treelite"
                if not os.path.exists(mp):
                    raise FileNotFoundError(f"Model file not found: {mp}")
                self.tl_model = treelite.Model.deserialize(mp)
                self.root.after(0, lambda: self.status_var.set("\u2713 Model loaded \u2014 131 trees \u00b7 26 features \u00b7 Ready"))
                self.root.after(0, lambda: self.lbl_model_info.config(text="\u2713 XGBoost model loaded\n131 trees \u00b7 26 features\nOFFLINE \u2014 no internet needed", fg=COL_STABLE))
                self.root.after(0, lambda: self.btn_upload.config(state="normal"))
                self.root.after(0, lambda: self.btn_manual_predict.config(state="normal"))
            except Exception as e:
                self.root.after(0, lambda: self.status_var.set(f"\u274c Startup error: {e}"))
                self.root.after(0, lambda: messagebox.showerror("Startup Error", f"Could not load model files:\n\n{e}\n\nEnsure all files are in the same folder as app.py"))
        threading.Thread(target=_load, daemon=True).start()

    # ── Batch Actions ─────────────────────────────────────────

    def _upload_csv(self):
        path = filedialog.askopenfilename(title="Select Student Data CSV", filetypes=[("CSV files","*.csv"),("All files","*.*")])
        if not path: return
        try:
            self.df_raw = load_and_validate_csv(path)
            n = len(self.df_raw)
            self.status_var.set(f"\u2713 Loaded: {os.path.basename(path)} \u2014 {n} students")
            self.btn_predict.config(state="normal")
            self.placeholder.config(text=f"\u2713 {n} students loaded. Click  Run Predictions  to analyse.")
        except Exception as e:
            messagebox.showerror("CSV Error", str(e))

    def _run_predictions_threaded(self):
        self.btn_predict.config(state="disabled", text="Running...")
        self.status_var.set("Running predictions \u2014 please wait...")
        threading.Thread(target=self._run_predictions, daemon=True).start()

    def _run_predictions(self):
        try:
            import treelite.gtil
            X      = preprocess_student_data(self.df_raw, self.scaler, self.pca, self.label_enc)
            raw    = treelite.gtil.predict(self.tl_model, X)
            scores = raw.flatten()
            records = []
            for i,(_,row) in enumerate(self.df_raw.iterrows()):
                score       = float(scores[i])
                ld_label    = interpret_ld_flag(X[i][25], self.label_enc)
                dist_label,_ = interpret_distraction(float(X[i][8]))
                records.append({'student_id': row.get('student_id',f'STU{i+1:04d}'),
                                'predicted_score': round(score,1), 'ld_risk': ld_label,
                                'distraction': dist_label, 'attendance': row.get('attendance_percentage','—'),
                                'reasoning': build_reasoning(row,score,ld_label,dist_label)})
            self.df_results = pd.DataFrame(records)
            self.root.after(0, self._populate_table)
            self.root.after(0, self._update_summary)
            self.root.after(0, lambda: self.btn_predict.config(state="normal", text="Run Predictions"))
            self.root.after(0, lambda: self.btn_export.config(state="normal"))
            self.root.after(0, lambda: self.status_var.set(f"\u2713 Done \u2014 {len(self.df_results)} students analysed"))
            self.root.after(0, lambda: self.placeholder.pack_forget())
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Prediction Error", str(e)))
            self.root.after(0, lambda: self.btn_predict.config(state="normal", text="Run Predictions"))

    def _populate_table(self, df=None):
        if df is None: df = self.df_results
        for r in self.tree.get_children(): self.tree.delete(r)
        if df is None or df.empty: return

        total      = len(df)
        total_pages = max(1, -(-total // MAX_TABLE_ROWS))  # ceiling division

        # Clamp current_page in case filter reduced total rows
        self.current_page = min(self.current_page, total_pages - 1)

        start      = self.current_page * MAX_TABLE_ROWS
        end        = min(start + MAX_TABLE_ROWS, total)
        display_df = df.iloc[start:end]

        for _,row in display_df.iterrows():
            self.tree.insert("","end", values=(
                row['student_id'], f"{row['predicted_score']:.1f} / 100",
                row['ld_risk'], row['distraction'],
                f"{row['attendance']}%", row['reasoning']
            ), tags=(row['ld_risk'],))

        # Update stat label
        self.lbl_showing.config(
            text=f"{start+1}\u2013{end} of {total}"
        )
        # Update page label
        self.lbl_page.config(
            text=f"Page {self.current_page+1} / {total_pages}"
        )
        # Enable / disable Prev and Next buttons
        self.btn_prev.config(
            state="normal" if self.current_page > 0 else "disabled"
        )
        self.btn_next.config(
            state="normal" if self.current_page < total_pages-1 else "disabled"
        )

    def _prev_page(self):
        self.current_page -= 1
        sel = self.filter_var.get()
        df  = self.df_results if sel == "All" else \
              self.df_results[self.df_results['ld_risk'] == sel]
        self._populate_table(df)

    def _next_page(self):
        self.current_page += 1
        sel = self.filter_var.get()
        df  = self.df_results if sel == "All" else \
              self.df_results[self.df_results['ld_risk'] == sel]
        self._populate_table(df)

    def _update_summary(self):
        df = self.df_results
        if df is None: return
        total = len(df)
        high   = (df['ld_risk']=='High LD Risk').sum()
        atrisk = (df['ld_risk']=='General At-Risk').sum()
        stable = (df['ld_risk']=='Stable').sum()
        avg    = df['predicted_score'].mean()
        self.lbl_total.config(text=str(total))
        self.lbl_high.config(text=f"{high}  ({high/total*100:.1f}%)")
        self.lbl_atrisk.config(text=f"{atrisk}  ({atrisk/total*100:.1f}%)")
        self.lbl_stable.config(text=f"{stable}  ({stable/total*100:.1f}%)")
        self.lbl_avg_score.config(text=f"{avg:.1f} / 100")

    def _apply_filter(self):
        if self.df_results is None: return
        self.current_page = 0
        sel = self.filter_var.get()
        self._populate_table(self.df_results if sel=="All" else self.df_results[self.df_results['ld_risk']==sel])

    def _sort_by(self, col):
        if self.df_results is None: return
        self.current_page = 0
        self.df_results.sort_values(col, inplace=True); self._populate_table()

    def _export_results(self):
        if self.df_results is None: return
        path = filedialog.asksaveasfilename(title="Save Results", defaultextension=".csv",
               filetypes=[("CSV files","*.csv")], initialfile="student_risk_report.csv")
        if not path: return
        try:
            self.df_results.to_csv(path, index=False)
            self.status_var.set(f"\u2713 Exported: {os.path.basename(path)}")
            messagebox.showinfo("Export Successful", f"Full results saved to:\n{path}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    # ── Manual Entry Action ───────────────────────────────────

    def _predict_manual(self):
        try:
            row = {}
            for key,label,hint,lo,hi in NUMERIC_FIELDS:
                try:    val = float(self.manual_vars[key].get())
                except Exception:
                    messagebox.showerror("Input Error", f"Invalid value for '{label}'. Enter a number {hint}."); return
                if not (lo <= val <= hi):
                    messagebox.showerror("Input Error", f"'{label}' must be between {lo} and {hi}. Got: {val}"); return
                row[key] = val
            for key in DROPDOWN_OPTIONS:
                row[key] = self.manual_vars[key].get()
            row['student_id'] = self.manual_id.get().strip() or "STU_MANUAL"
            score, ld_label, dist_label, reasoning = run_single_prediction(row, self.scaler, self.pca, self.label_enc, self.tl_model)
            rc = {'High LD Risk':COL_HIGH,'General At-Risk':COL_ATRISK,'Stable':COL_STABLE}.get(ld_label,TXT_MAIN)
            rb = {'High LD Risk':COL_HIGH_BG,'General At-Risk':COL_ATRISK_BG,'Stable':COL_STABLE_BG}.get(ld_label,BG_CARD)
            self.mrf.config(bg=rb, highlightbackground=rc, highlightthickness=2)
            for l in (self.lbl_r_title,self.lbl_r_score,self.lbl_r_risk,self.lbl_r_dist,self.lbl_r_rsn):
                l.config(bg=rb)
            self.lbl_r_title.config(text=f"Result for Student: {row['student_id']}")
            self.lbl_r_score.config(text=f"Predicted Exam Score:  {score:.1f} / 100", fg=TXT_MAIN)
            self.lbl_r_risk.config(text=f"LD Risk:  {ld_label}", fg=rc)
            self.lbl_r_dist.config(text=f"Distraction Level:  {dist_label}")
            self.lbl_r_rsn.config(text=f"Reasoning:  {reasoning}")
            self.status_var.set(f"\u2713 Manual prediction: {row['student_id']}  Score: {score:.1f}  |  Risk: {ld_label}")
        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))

    # ── Widget Helpers ────────────────────────────────────────

    def _lbtn(self, p, text, color, cmd, state="normal"):
        btn = tk.Button(p, text=text, font=FONT_BODY, bg=color, fg=TXT_LIGHT,
                        relief="flat", cursor="hand2", padx=10, pady=7, state=state, command=cmd)
        btn.pack(fill="x", padx=14, pady=3)
        btn.bind("<Enter>", lambda e,b=btn,c=color: b.config(bg=self._dk(c)))
        btn.bind("<Leave>", lambda e,b=btn,c=color: b.config(bg=c))
        return btn

    def _div(self, p):
        tk.Frame(p, bg="#E2E8F0", height=1).pack(fill="x", padx=14, pady=10)

    def _stat(self, p, label, value, color=TXT_MAIN):
        f = tk.Frame(p, bg=BG_CARD); f.pack(fill="x", padx=14, pady=2)
        tk.Label(f, text=label, font=FONT_SMALL, bg=BG_CARD, fg=TXT_MUTED).pack(side="left")
        lbl = tk.Label(f, text=value, font=("Segoe UI",10,"bold"), bg=BG_CARD, fg=color)
        lbl.pack(side="right"); return lbl

    def _dk(self, h):
        return "#{:02x}{:02x}{:02x}".format(
            max(0,int(h[1:3],16)-20), max(0,int(h[3:5],16)-20), max(0,int(h[5:7],16)-20))

if __name__ == "__main__":
    root = tk.Tk()
    app  = EarlyWarningApp(root)
    root.mainloop()