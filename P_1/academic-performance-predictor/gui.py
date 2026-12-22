from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext

import pandas as pd

from src.evaluate import main as run_evaluate
from src.predict import predict_students
from src.train import main as run_train


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Academic Performance Predictor")
        self.geometry("760x520")

        self.csv_var = tk.StringVar(value="data/sample/custom_students.csv")
        self.include_grades_var = tk.BooleanVar(value=False)

        top = tk.Frame(self, padx=8, pady=8)
        top.pack(fill=tk.X)

        tk.Button(top, text="Train Models", command=self.on_train).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="Evaluate Test Set", command=self.on_evaluate).pack(side=tk.LEFT, padx=2)
        tk.Checkbutton(
            top,
            text="Include G1/G2 (late-term)",
            variable=self.include_grades_var,
        ).pack(side=tk.LEFT, padx=8)

        csv_row = tk.Frame(self, padx=8, pady=4)
        csv_row.pack(fill=tk.X)

        tk.Label(csv_row, text="Student CSV:").pack(side=tk.LEFT)
        tk.Entry(csv_row, textvariable=self.csv_var, width=52).pack(side=tk.LEFT, padx=4)
        tk.Button(csv_row, text="Browse...", command=self.browse_csv).pack(side=tk.LEFT, padx=2)
        tk.Button(csv_row, text="Predict CSV", command=self.on_predict_csv).pack(side=tk.LEFT, padx=2)

        btn_row = tk.Frame(self, padx=8, pady=4)
        btn_row.pack(fill=tk.X)
        tk.Button(btn_row, text="Predict Single Student...", command=self.open_single_form).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_row, text="Clear Output", command=self.clear_output).pack(side=tk.LEFT, padx=8)

        self.output = scrolledtext.ScrolledText(self, wrap=tk.WORD, font=("Consolas", 10))
        self.output.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def log(self, text: str) -> None:
        self.after(0, lambda: (self.output.insert(tk.END, text + "\n"), self.output.see(tk.END)))

    def clear_output(self) -> None:
        self.output.delete("1.0", tk.END)

    def browse_csv(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.csv_var.set(path)

    def run_bg(self, label: str, fn) -> None:
        def worker():
            self.log(f"--- {label} ---")
            try:
                fn()
            except Exception as exc:
                self.log(f"ERROR: {exc}")
                self.after(0, lambda: messagebox.showerror(label, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def on_train(self) -> None:
        inc = self.include_grades_var.get()
        self.run_bg("Train", lambda: run_train(include_prior_grades=inc))

    def on_evaluate(self) -> None:
        inc = self.include_grades_var.get()
        self.run_bg("Evaluate", lambda: run_evaluate(include_prior_grades=inc))

    def on_predict_csv(self) -> None:
        path = Path(self.csv_var.get().strip())
        if not path.exists():
            messagebox.showerror("Missing file", f"CSV not found: {path}")
            return

        def task():
            df = pd.read_csv(path, sep=",")
            res = predict_students(df)
            self.log(res.to_string(index=False))

        self.run_bg("Predict CSV", task)

    def open_single_form(self) -> None:
        win = tk.Toplevel(self)
        win.title("Single Student Input")

        defaults = {
            "school": "GP", "sex": "F", "age": "17", "address": "U", "famsize": "GT3",
            "Pstatus": "T", "Medu": "3", "Fedu": "3", "Mjob": "other", "Fjob": "other",
            "reason": "course", "guardian": "mother", "traveltime": "1", "studytime": "2",
            "failures": "0", "schoolsup": "no", "famsup": "yes", "paid": "no",
            "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes",
            "romantic": "no", "famrel": "4", "freetime": "3", "goout": "3",
            "Dalc": "1", "Walc": "2", "health": "4", "absences": "4",
        }
        int_cols = {"age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"}
        entries = {}

        canvas = tk.Canvas(win, width=320, height=420)
        scrollbar = tk.Scrollbar(win, orient="vertical", command=canvas.yview)
        form = tk.Frame(canvas)
        form.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=form, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        for r, (k, v) in enumerate(defaults.items()):
            tk.Label(form, text=k, anchor="w", width=14).grid(row=r, column=0, padx=4, pady=2)
            ent = tk.Entry(form, width=18)
            ent.insert(0, v)
            ent.grid(row=r, column=1, padx=4, pady=2)
            entries[k] = ent

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        def submit() -> None:
            record = {}
            for k, ent in entries.items():
                val = ent.get().strip()
                record[k] = int(val) if k in int_cols else val
            win.destroy()
            self.run_bg("Predict Single", lambda: self.log(predict_students(pd.DataFrame([record])).to_string(index=False)))

        tk.Button(win, text="Run Prediction", command=submit).pack(pady=6)


if __name__ == "__main__":
    App().mainloop()