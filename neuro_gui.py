"""
Neuro Federated Learning GUI
============================
A Tkinter-based GUI for the Synaptic Density Score (SDS) prediction project.
Covers: Phase 1 (Centralized), Phase 2-3 (Federated + HE), Phase 4 (Comparison),
        Phase 5 (Explainability), and Prediction.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import os
import sys
import numpy as np

from model_pipeline import (
    PIPELINE_VERSION,
    explain_model,
    load_and_preprocess,
    predict_sds,
    train_centralized_model,
    train_federated_model,
)

# ─────────────────────────────────────────────
# THEME & COLOURS
# ─────────────────────────────────────────────
BG         = "#0f1117"
PANEL      = "#1a1d27"
CARD       = "#22263a"
ACCENT     = "#7c6af7"        # purple
ACCENT2    = "#4fc3f7"        # sky-blue
SUCCESS    = "#43e97b"
WARNING    = "#f7c948"
DANGER     = "#f75a5a"
TEXT       = "#e8eaf6"
SUBTEXT    = "#9e9ea8"
BORDER     = "#2e3250"
BTN_FG     = "#ffffff"
FONT_H1    = ("Segoe UI", 20, "bold")
FONT_H2    = ("Segoe UI", 13, "bold")
FONT_H3    = ("Segoe UI", 11, "bold")
FONT_BODY  = ("Segoe UI", 10)
FONT_SMALL = ("Segoe UI", 9)
FONT_MONO  = ("Consolas", 9)

# Plot palette (kept separate from dark GUI palette).
PLOT_BG       = "#ffffff"
PLOT_TEXT     = "#111111"
PLOT_BORDER   = "#5f6b7a"

# ─────────────────────────────────────────────
# HELPER WIDGETS
# ─────────────────────────────────────────────
class Card(tk.Frame):
    def __init__(self, parent, **kw):
        super().__init__(parent, bg=CARD, bd=0, relief="flat",
                         highlightbackground=BORDER, highlightthickness=1, **kw)

class SectionLabel(tk.Label):
    def __init__(self, parent, text, **kw):
        super().__init__(parent, text=text, font=FONT_H2,
                         fg=ACCENT, bg=parent["bg"], anchor="w", **kw)

class BodyLabel(tk.Label):
    def __init__(self, parent, text="", **kw):
        super().__init__(parent, text=text, font=FONT_BODY,
                         fg=TEXT, bg=parent["bg"], anchor="w", **kw)

class SubLabel(tk.Label):
    def __init__(self, parent, text="", **kw):
        super().__init__(parent, text=text, font=FONT_SMALL,
                         fg=SUBTEXT, bg=parent["bg"], anchor="w", **kw)

class AccentButton(tk.Button):
    def __init__(self, parent, text, command=None, color=None, **kw):
        c = color or ACCENT
        super().__init__(parent, text=text, command=command,
                         bg=c, fg=BTN_FG, font=FONT_H3, relief="flat",
                         activebackground=ACCENT2, activeforeground=BTN_FG,
                         cursor="hand2", padx=14, pady=7, bd=0, **kw)

class OutlineButton(tk.Button):
    def __init__(self, parent, text, command=None, **kw):
        super().__init__(parent, text=text, command=command,
                         bg=CARD, fg=ACCENT, font=FONT_BODY, relief="flat",
                         activebackground=BORDER, activeforeground=ACCENT,
                         cursor="hand2", padx=10, pady=5, bd=1,
                         highlightbackground=ACCENT, highlightthickness=1, **kw)

class Separator(tk.Frame):
    def __init__(self, parent, **kw):
        super().__init__(parent, bg=BORDER, height=1, **kw)

class MetricCard(tk.Frame):
    def __init__(self, parent, label, value="—", color=ACCENT, **kw):
        super().__init__(parent, bg=CARD, padx=18, pady=12,
                         highlightbackground=BORDER, highlightthickness=1, **kw)
        tk.Label(self, text=label, font=FONT_SMALL, fg=SUBTEXT, bg=CARD).pack(anchor="w")
        self.val_lbl = tk.Label(self, text=value, font=("Segoe UI", 22, "bold"),
                                fg=color, bg=CARD)
        self.val_lbl.pack(anchor="w")

    def set(self, value):
        self.val_lbl.config(text=value)

class SpinRow(tk.Frame):
    """Label + Spinbox row inside a card."""
    def __init__(self, parent, label, var, from_, to, increment=1, tip="", **kw):
        super().__init__(parent, bg=parent["bg"], **kw)
        tk.Label(self, text=label, font=FONT_BODY, fg=TEXT,
                 bg=self["bg"], width=26, anchor="w").pack(side="left")
        sb = tk.Spinbox(self, textvariable=var, from_=from_, to=to,
                        increment=increment, width=9, font=FONT_BODY,
                        bg=PANEL, fg=TEXT, insertbackground=TEXT,
                        buttonbackground=BORDER, relief="flat",
                        highlightbackground=BORDER, highlightthickness=1)
        sb.pack(side="left", padx=6)
        if tip:
            tk.Label(self, text=tip, font=FONT_SMALL, fg=SUBTEXT,
                     bg=self["bg"]).pack(side="left")

class ComboRow(tk.Frame):
    def __init__(self, parent, label, var, values, **kw):
        super().__init__(parent, bg=parent["bg"], **kw)
        tk.Label(self, text=label, font=FONT_BODY, fg=TEXT,
                 bg=self["bg"], width=26, anchor="w").pack(side="left")
        cb = ttk.Combobox(self, textvariable=var, values=values,
                          state="readonly", width=20, font=FONT_BODY)
        cb.pack(side="left", padx=6)

class EntryRow(tk.Frame):
    def __init__(self, parent, label, var, width=14, **kw):
        super().__init__(parent, bg=parent["bg"], **kw)
        tk.Label(self, text=label, font=FONT_BODY, fg=TEXT,
                 bg=self["bg"], width=22, anchor="w").pack(side="left")
        tk.Entry(self, textvariable=var, width=width, font=FONT_BODY,
                 bg=PANEL, fg=TEXT, insertbackground=TEXT,
                 relief="flat", highlightbackground=BORDER,
                 highlightthickness=1).pack(side="left", padx=6)

# ─────────────────────────────────────────────
# CONSOLE WIDGET
# ─────────────────────────────────────────────
class Console(tk.Frame):
    def __init__(self, parent, **kw):
        super().__init__(parent, bg=PANEL, **kw)
        header = tk.Frame(self, bg=PANEL)
        header.pack(fill="x", padx=8, pady=(6, 0))
        tk.Label(header, text="● Console Output", font=FONT_SMALL,
                 fg=SUCCESS, bg=PANEL).pack(side="left")
        OutlineButton(header, "Clear", command=self.clear).pack(side="right")

        self.text = scrolledtext.ScrolledText(
            self, height=14, font=FONT_MONO, bg="#0a0c14", fg=SUCCESS,
            insertbackground=SUCCESS, relief="flat", state="disabled",
            wrap="word", bd=0
        )
        self.text.pack(fill="both", expand=True, padx=8, pady=6)

    def log(self, msg, tag=None):
        self.text.config(state="normal")
        self.text.insert("end", msg + "\n")
        self.text.see("end")
        self.text.config(state="disabled")

    def clear(self):
        self.text.config(state="normal")
        self.text.delete("1.0", "end")
        self.text.config(state="disabled")

# ─────────────────────────────────────────────
# STATUS BAR
# ─────────────────────────────────────────────
class StatusBar(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=PANEL, pady=4)
        self._dot = tk.Label(self, text="●", font=FONT_SMALL, fg=SUCCESS, bg=PANEL)
        self._dot.pack(side="left", padx=(10, 4))
        self._lbl = tk.Label(self, text="Ready", font=FONT_SMALL, fg=SUBTEXT, bg=PANEL)
        self._lbl.pack(side="left")
        self._prog = ttk.Progressbar(self, mode="indeterminate", length=140)
        self._prog.pack(side="right", padx=10)

    def set(self, msg, running=False, color=SUCCESS):
        self._dot.config(fg=color)
        self._lbl.config(text=msg)
        if running:
            self._prog.start(12)
        else:
            self._prog.stop()

# ─────────────────────────────────────────────
# PAGE BASE
# ─────────────────────────────────────────────
class Page(tk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=BG)
        self.app = app

    def log(self, msg):
        self.app.console.log(msg)

    def set_status(self, msg, running=False, color=SUCCESS):
        self.app.status.set(msg, running=running, color=color)

    def show_figure(self, title, fig):
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        except Exception as exc:
            messagebox.showerror("Plot Error", f"Matplotlib backend unavailable: {exc}")
            return

        win = tk.Toplevel(self)
        win.title(title)
        win.configure(bg=BG)
        win.geometry("960x560")

        toolbar_frame = tk.Frame(win, bg=BG)
        toolbar_frame.pack(side="top", fill="x")

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
        toolbar.update()

    def style_axis(self, ax):
        ax.set_facecolor(PLOT_BG)
        ax.tick_params(axis="both", colors=PLOT_TEXT, labelsize=9)
        ax.xaxis.label.set_color(PLOT_TEXT)
        ax.yaxis.label.set_color(PLOT_TEXT)
        ax.title.set_color(PLOT_TEXT)
        for spine in ax.spines.values():
            spine.set_color(PLOT_BORDER)

    def style_legend(self, legend):
        if legend is None:
            return
        frame = legend.get_frame()
        frame.set_facecolor(PLOT_BG)
        frame.set_edgecolor(PLOT_BORDER)
        for txt in legend.get_texts():
            txt.set_color(PLOT_TEXT)

    def style_colorbar(self, cbar):
        cbar.ax.yaxis.set_tick_params(color=PLOT_TEXT)
        for tick in cbar.ax.get_yticklabels():
            tick.set_color(PLOT_TEXT)
        cbar.outline.set_edgecolor(PLOT_BORDER)
        cbar.ax.yaxis.label.set_color(PLOT_TEXT)

    def annotate_bars(self, ax, bars):
        for bar in bars:
            h = float(bar.get_height())
            x = bar.get_x() + bar.get_width() / 2
            va = "bottom" if h >= 0 else "top"
            pad = 0.01 * max(1.0, abs(h))
            y = h + pad if h >= 0 else h - pad
            ax.text(x, y, f"{h:.3f}", ha="center", va=va, fontsize=8, color=PLOT_TEXT)

# ═══════════════════════════════════════════════════════════════
# PAGE 1 — DATA & PREPROCESSING
# ═══════════════════════════════════════════════════════════════
class DataPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self._build()

    def _build(self):
        tk.Label(self, text="📂  Data & Preprocessing", font=FONT_H1,
                 fg=TEXT, bg=BG).pack(anchor="w", padx=30, pady=(24, 4))
        SubLabel(self, text="Configure patient IDs, base path, and synaptic gene targets.").pack(
            anchor="w", padx=30, pady=(0, 16))

        # ── Base path ──
        path_card = Card(self)
        path_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(path_card, "Drive / Base Path").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(path_card).pack(fill="x", padx=16)

        row = tk.Frame(path_card, bg=CARD)
        row.pack(fill="x", padx=16, pady=10)
        self.path_var = tk.StringVar(value="Select the base path...")
        tk.Entry(row, textvariable=self.path_var, width=54, font=FONT_BODY,
                 bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat",
                 highlightbackground=BORDER, highlightthickness=1).pack(side="left")
        OutlineButton(row, "Browse…", command=self._browse).pack(side="left", padx=8)

        # ── Patient IDs ──
        pid_card = Card(self)
        pid_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(pid_card, "Patient IDs  (one per line)").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(pid_card).pack(fill="x", padx=16)

        default_pids = (
            "normalized_microarray_donor15697\n"
            "normalized_microarray_donor15496\n"
            "normalized_microarray_donor14380\n"
            "normalized_microarray_donor12876\n"
            "normalized_microarray_donor10021\n"
            "normalized_microarray_donor9861"
        )
        self.pid_text = tk.Text(pid_card, height=7, font=FONT_MONO,
                                bg=PANEL, fg=ACCENT2, insertbackground=TEXT,
                                relief="flat", padx=8, pady=6)
        self.pid_text.insert("1.0", default_pids)
        self.pid_text.pack(fill="x", padx=16, pady=10)

        # ── Synaptic genes ──
        gene_card = Card(self)
        gene_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(gene_card, "Synaptic Genes").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(gene_card).pack(fill="x", padx=16)

        self.gene_frame = tk.Frame(gene_card, bg=CARD)
        self.gene_frame.pack(fill="x", padx=16, pady=10)

        self.gene_vars = {}
        default_genes = ['SV2A', 'SYN1', 'SYT1', 'SNAP25', 'SYP', 'PSD95', 'VAMP2', 'GAP43', 'CAMK2A']
        for i, g in enumerate(default_genes):
            v = tk.BooleanVar(value=True)
            self.gene_vars[g] = v
            cb = tk.Checkbutton(self.gene_frame, text=g, variable=v, font=FONT_BODY,
                                fg=TEXT, bg=CARD, selectcolor=PANEL,
                                activebackground=CARD, activeforeground=ACCENT,
                                relief="flat", cursor="hand2")
            cb.grid(row=i // 5, column=i % 5, sticky="w", padx=10, pady=2)

        # ── Run button ──
        btn_row = tk.Frame(self, bg=BG)
        btn_row.pack(anchor="w", padx=30, pady=14)
        AccentButton(btn_row, "▶  Run Preprocessing", command=self._run).pack(side="left", padx=4)
        AccentButton(btn_row, "💾  Export CSV", command=self._export,
                     color=CARD).pack(side="left", padx=4)

    def _browse(self):
        d = filedialog.askdirectory()
        if d:
            self.path_var.set(d)

    def _run(self):
        genes = [g for g, v in self.gene_vars.items() if v.get()]
        pids  = [p.strip() for p in self.pid_text.get("1.0", "end").splitlines() if p.strip()]
        if not genes:
            messagebox.showwarning("Missing genes", "Select at least one gene.")
            return
        if not pids:
            messagebox.showwarning("Missing patient IDs", "Provide at least one patient ID.")
            return
        if not os.path.isdir(self.path_var.get()):
            messagebox.showwarning("Invalid base path", "Select a valid base path directory.")
            return

        self.log(f"[Preprocessing] Base path : {self.path_var.get()}")
        self.log(f"[Preprocessing] Patients  : {len(pids)}")
        self.log(f"[Preprocessing] Genes     : {', '.join(genes)}")
        self.set_status("Preprocessing…", running=True, color=WARNING)

        def _work():
            try:
                processed = load_and_preprocess(self.path_var.get(), pids, genes)
                self.app.processed_data = processed
                self.app.centralized_model = None
                self.app.federated_model = None
                self.app.centralized_result = None
                self.app.federated_result = None

                for pid, rows in processed["summary"]["patient_rows"].items():
                    self.log(f"  ✔ {pid}  →  {rows} samples")
                if processed["summary"].get("missing_feature_genes"):
                    self.log(
                        "  ⚠ Missing genes in data: "
                        + ", ".join(processed["summary"]["missing_feature_genes"])
                    )
                for err in processed["summary"]["errors"]:
                    self.log(f"  ⚠ {err}")

                self.log(
                    f"[Preprocessing] Combined dataset created  ✓  rows={processed['summary']['rows_total']}"
                )
                self.log(f"[Preprocessing] Pipeline version: {PIPELINE_VERSION}")
                self.log(f"[Preprocessing] Active features: {', '.join(processed['feature_names'])}")
                self.set_status("Preprocessing complete", color=SUCCESS)
            except Exception as exc:
                self.log(f"[Preprocessing] Failed: {exc}")
                self.set_status("Preprocessing failed", color=DANGER)
                messagebox.showerror("Preprocessing Error", str(exc))

        threading.Thread(target=_work, daemon=True).start()

    def _export(self):
        if self.app.processed_data is None:
            messagebox.showwarning("No data", "Run preprocessing before exporting.")
            return

        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return

        try:
            export_path = os.path.abspath(os.path.expanduser(path))
            export_dir = os.path.dirname(export_path)
            if export_dir and not os.path.isdir(export_dir):
                raise FileNotFoundError(f"Export directory does not exist: {export_dir}")

            df = self.app.processed_data.get("combined_df")
            if df is None:
                df = self.app.processed_data.get("model_df")
            if df is None:
                raise ValueError("No dataframe available to export")

            df.to_csv(export_path, index=False, encoding="utf-8-sig")
            if not os.path.isfile(export_path):
                raise IOError(f"CSV file was not created: {export_path}")

            file_size = os.path.getsize(export_path)
            if file_size <= 0:
                raise IOError(f"CSV file is empty: {export_path}")

            self.log(
                f"[Export] Saved to {export_path}  (rows={len(df)}, bytes={file_size})"
            )
            messagebox.showinfo("Export Complete", f"CSV exported to:\n{export_path}")
        except Exception as exc:
            self.log(f"[Export] Failed: {exc}")
            messagebox.showerror("Export Error", str(exc))


# ═══════════════════════════════════════════════════════════════
# PAGE 2 — CENTRALIZED TRAINING
# ═══════════════════════════════════════════════════════════════
class CentralizedPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self._build()

    def _build(self):
        tk.Label(self, text="🧠  Centralized Training (Phase 1)", font=FONT_H1,
                 fg=TEXT, bg=BG).pack(anchor="w", padx=30, pady=(24, 4))
        SubLabel(self, text="Train Linear Regression, Ridge, Lasso, and MLP on combined data.").pack(
            anchor="w", padx=30, pady=(0, 16))

        # ── Hyperparameters ──
        hp_card = Card(self)
        hp_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(hp_card, "Hyperparameters").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(hp_card).pack(fill="x", padx=16)

        hp_inner = tk.Frame(hp_card, bg=CARD)
        hp_inner.pack(fill="x", padx=16, pady=10)

        self.ridge_alpha  = tk.DoubleVar(value=1.0)
        self.lasso_alpha  = tk.DoubleVar(value=0.1)
        self.mlp_iter     = tk.IntVar(value=500)
        self.test_split   = tk.DoubleVar(value=0.2)
        self.random_seed  = tk.IntVar(value=42)

        SpinRow(hp_inner, "Ridge α",           self.ridge_alpha, 0.01, 100, 0.1).pack(anchor="w", pady=3)
        SpinRow(hp_inner, "Lasso α",           self.lasso_alpha, 0.001, 10, 0.01).pack(anchor="w", pady=3)
        SpinRow(hp_inner, "MLP max_iter",      self.mlp_iter,   50, 5000, 50).pack(anchor="w", pady=3)
        SpinRow(hp_inner, "Test split ratio",  self.test_split, 0.05, 0.5, 0.05).pack(anchor="w", pady=3)
        SpinRow(hp_inner, "Random seed",       self.random_seed, 0, 999, 1).pack(anchor="w", pady=3)

        # ── Model checkboxes ──
        model_card = Card(self)
        model_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(model_card, "Models to Train").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(model_card).pack(fill="x", padx=16)

        mf = tk.Frame(model_card, bg=CARD)
        mf.pack(fill="x", padx=16, pady=10)
        self.model_vars = {}
        for i, m in enumerate(["LinearRegression", "Ridge", "Lasso", "MLPRegressor"]):
            v = tk.BooleanVar(value=True)
            self.model_vars[m] = v
            tk.Checkbutton(mf, text=m, variable=v, font=FONT_BODY,
                           fg=TEXT, bg=CARD, selectcolor=PANEL,
                           activebackground=CARD, relief="flat",
                           cursor="hand2").grid(row=0, column=i, padx=10)

        # ── Metrics display ──
        met_frame = tk.Frame(self, bg=BG)
        met_frame.pack(fill="x", padx=30, pady=10)
        self.met_r2  = MetricCard(met_frame, "Best R² Score",  "—", ACCENT)
        self.met_mae = MetricCard(met_frame, "Best MAE",       "—", ACCENT2)
        self.met_mod = MetricCard(met_frame, "Best Model",     "—", SUCCESS)
        for w in (self.met_r2, self.met_mae, self.met_mod):
            w.pack(side="left", padx=6)

        # ── Buttons ──
        btn_row = tk.Frame(self, bg=BG)
        btn_row.pack(anchor="w", padx=30, pady=14)
        AccentButton(btn_row, "▶  Train All Models", command=self._train).pack(side="left", padx=4)
        AccentButton(btn_row, "📊  View Plots",       command=self._plots, color=CARD).pack(side="left", padx=4)

    def _train(self):
        selected = [m for m, v in self.model_vars.items() if v.get()]
        if not selected:
            messagebox.showwarning("No models", "Select at least one model.")
            return
        if self.app.processed_data is None:
            messagebox.showwarning("Preprocessing required", "Run preprocessing before training.")
            return

        self.set_status("Training centralized models…", running=True, color=WARNING)
        self.log(f"[Centralized] Training: {', '.join(selected)}")

        def _work():
            try:
                X = self.app.processed_data["X"]
                y = self.app.processed_data["y"]
                feature_names = self.app.processed_data["feature_names"]
                train_config = {
                    "ridge_alpha": float(self.ridge_alpha.get()),
                    "lasso_alpha": float(self.lasso_alpha.get()),
                    "mlp_max_iter": int(self.mlp_iter.get()),
                    "test_size": float(self.test_split.get()),
                    "random_seed": int(self.random_seed.get()),
                }
                result = train_centralized_model(X, y, selected_models=selected, train_config=train_config)

                result["model_bundle"]["feature_names"] = feature_names
                result["model_bundle"]["feature_defaults"] = self.app.processed_data.get("feature_defaults", {})
                result["model_bundle"]["scaler_x"] = self.app.processed_data.get("scaler_x")
                self.app.centralized_model = result["model_bundle"]
                self.app.centralized_result = result

                for model_name, vals in result["all_metrics"].items():
                    self.log(f"  {model_name:22s} R²={vals['r2']:.4f}  MAE={vals['mae']:.4f}")

                for model_name in result.get("unavailable_models", []):
                    if model_name in selected:
                        self.log(f"  ⚠ {model_name:22s} unavailable in current environment")

                for model_name, reason in result.get("failed_models", {}).items():
                    self.log(f"  ⚠ {model_name:22s} failed: {reason}")

                best_name = result["best_model_name"]
                self.met_r2.set(f"{result['best_metrics']['r2']:.4f}")
                self.met_mae.set(f"{result['best_metrics']['mae']:.4f}")
                self.met_mod.set(best_name)
                self.log(f"[Centralized] Best model: {best_name}  ✓")
                self.set_status("Centralized training complete", color=SUCCESS)
            except Exception as exc:
                self.log(f"[Centralized] Failed: {exc}")
                self.set_status("Centralized training failed", color=DANGER)
                messagebox.showerror("Centralized Training Error", str(exc))

        threading.Thread(target=_work, daemon=True).start()

    def _plots(self):
        if self.app.centralized_result is None:
            messagebox.showwarning("No data", "Train centralized models before plotting.")
            return

        try:
            from matplotlib.figure import Figure
        except Exception as exc:
            messagebox.showerror("Plot Error", f"Matplotlib is not available: {exc}")
            return

        metrics = self.app.centralized_result.get("all_metrics", {})
        if not metrics:
            messagebox.showwarning("No metrics", "No centralized metrics found to plot.")
            return

        model_names = list(metrics.keys())
        r2_vals = [metrics[m]["r2"] for m in model_names]
        mae_vals = [metrics[m]["mae"] for m in model_names]
        palette = ["#4fc3f7", "#43e97b", "#f7c948", "#f78fb3", "#7bdff2", "#b8f2e6"]
        model_colors = [palette[i % len(palette)] for i in range(len(model_names))]

        fig = Figure(figsize=(10, 4.8), dpi=100)
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)
        fig.patch.set_facecolor(PLOT_BG)
        self.style_axis(ax1)
        self.style_axis(ax2)

        bars1 = ax1.bar(model_names, r2_vals, color=model_colors)
        ax1.set_title("Centralized: R² by Model", color=PLOT_TEXT)
        ax1.set_xlabel("Model", color=PLOT_TEXT)
        ax1.set_ylabel("R²", color=PLOT_TEXT)
        ax1.tick_params(axis="x", rotation=30)
        ax1.grid(axis="y", alpha=0.25)
        self.annotate_bars(ax1, bars1)

        bars2 = ax2.bar(model_names, mae_vals, color=model_colors)
        ax2.set_title("Centralized: MAE by Model", color=PLOT_TEXT)
        ax2.set_xlabel("Model", color=PLOT_TEXT)
        ax2.set_ylabel("MAE", color=PLOT_TEXT)
        ax2.tick_params(axis="x", rotation=30)
        ax2.grid(axis="y", alpha=0.25)
        self.annotate_bars(ax2, bars2)

        fig.tight_layout()
        self.show_figure("Centralized Training Plots", fig)


# ═══════════════════════════════════════════════════════════════
# PAGE 3 — FEDERATED TRAINING
# ═══════════════════════════════════════════════════════════════
class FederatedPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self._build()

    def _build(self):
        tk.Label(self, text="🔒  Federated + HE Training (Phase 2–3)", font=FONT_H1,
                 fg=TEXT, bg=BG).pack(anchor="w", padx=30, pady=(24, 4))
        SubLabel(self, text="Configure federated rounds, HE scheme, DNN / MLP architecture, and run simulation.").pack(
            anchor="w", padx=30, pady=(0, 16))

        # ── FL settings ──
        fl_card = Card(self)
        fl_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(fl_card, "Federated Learning Settings").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(fl_card).pack(fill="x", padx=16)
        fl_inner = tk.Frame(fl_card, bg=CARD)
        fl_inner.pack(fill="x", padx=16, pady=10)

        self.fl_rounds     = tk.IntVar(value=35)
        self.fl_clients    = tk.IntVar(value=6)
        self.fl_frac_fit   = tk.DoubleVar(value=1.0)
        self.fl_epochs     = tk.IntVar(value=30)
        self.fl_batch      = tk.IntVar(value=32)
        self.he_scheme     = tk.StringVar(value="CKKS")
        self.poly_degree   = tk.IntVar(value=8192)
        self.global_scale  = tk.IntVar(value=40)

        SpinRow(fl_inner, "Federated Rounds",      self.fl_rounds,   1, 200).pack(anchor="w", pady=3)
        SpinRow(fl_inner, "Number of Clients",     self.fl_clients,  2, 20).pack(anchor="w", pady=3)
        SpinRow(fl_inner, "Fraction Fit (0–1)",    self.fl_frac_fit, 0.1, 1.0, 0.1).pack(anchor="w", pady=3)
        SpinRow(fl_inner, "Local Epochs / Round",  self.fl_epochs,   1, 200).pack(anchor="w", pady=3)
        SpinRow(fl_inner, "Batch Size",            self.fl_batch,    8, 512, 8).pack(anchor="w", pady=3)
        he_row = tk.Frame(fl_inner, bg=CARD)
        he_row.pack(anchor="w", pady=3)
        tk.Label(he_row, text="HE Scheme", font=FONT_BODY, fg=TEXT,
             bg=CARD, width=26, anchor="w").pack(side="left")
        tk.Label(he_row, text="CKKS", font=FONT_BODY, fg=ACCENT2,
             bg=CARD, width=20, anchor="w").pack(side="left", padx=6)
        SpinRow(fl_inner, "Poly Modulus Degree",   self.poly_degree, 4096, 32768, 4096,
                tip="(must be power of 2)").pack(anchor="w", pady=3)
        SpinRow(fl_inner, "Global Scale (2^n)",    self.global_scale, 20, 60).pack(anchor="w", pady=3)

        # ── DNN architecture ──
        dnn_card = Card(self)
        dnn_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(dnn_card, "MLP Architecture  (hidden layers)").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(dnn_card).pack(fill="x", padx=16)
        dnn_inner = tk.Frame(dnn_card, bg=CARD)
        dnn_inner.pack(fill="x", padx=16, pady=10)

        self.dnn_l1 = tk.IntVar(value=192)
        self.dnn_l2 = tk.IntVar(value=128)
        self.dnn_l3 = tk.IntVar(value=32)
        self.dnn_l4 = tk.IntVar(value=16)
        self.dnn_drop1 = tk.DoubleVar(value=0.2)
        self.dnn_drop2 = tk.DoubleVar(value=0.1)
        self.dnn_lr    = tk.DoubleVar(value=0.001)

        SpinRow(dnn_inner, "Layer 1 units",   self.dnn_l1,   8, 512, 8).pack(anchor="w", pady=3)
        SpinRow(dnn_inner, "Layer 2 units",   self.dnn_l2,   8, 512, 8).pack(anchor="w", pady=3)
        SpinRow(dnn_inner, "Layer 3 units",   self.dnn_l3,   8, 256, 8).pack(anchor="w", pady=3)
        SpinRow(dnn_inner, "Layer 4 units",   self.dnn_l4,   4, 128, 4).pack(anchor="w", pady=3)
        SpinRow(dnn_inner, "Dropout 1",       self.dnn_drop1, 0.0, 0.8, 0.05).pack(anchor="w", pady=3)
        SpinRow(dnn_inner, "Dropout 2",       self.dnn_drop2, 0.0, 0.8, 0.05).pack(anchor="w", pady=3)
        SpinRow(dnn_inner, "Learning Rate",   self.dnn_lr,    0.0001, 0.1, 0.0001).pack(anchor="w", pady=3)

        # ── Progress & metrics ──
        prog_card = Card(self)
        prog_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(prog_card, "Training Progress").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(prog_card).pack(fill="x", padx=16)

        prog_inner = tk.Frame(prog_card, bg=CARD)
        prog_inner.pack(fill="x", padx=16, pady=10)
        tk.Label(prog_inner, text="Round:", font=FONT_BODY, fg=SUBTEXT, bg=CARD).pack(side="left")
        self.round_lbl = tk.Label(prog_inner, text="0 / 0", font=FONT_H3, fg=ACCENT, bg=CARD)
        self.round_lbl.pack(side="left", padx=6)

        self.prog_bar = ttk.Progressbar(prog_card, length=600, mode="determinate")
        self.prog_bar.pack(padx=16, pady=(0, 10))

        met_frame = tk.Frame(self, bg=BG)
        met_frame.pack(fill="x", padx=30, pady=6)
        self.fed_r2  = MetricCard(met_frame, "Final R² (Federated MLP)",  "—", ACCENT)
        self.fed_mae = MetricCard(met_frame, "Final MAE (Federated MLP)", "—", ACCENT2)
        self.mlp_r2  = MetricCard(met_frame, "Effective Model", "—", SUCCESS)
        for w in (self.fed_r2, self.fed_mae, self.mlp_r2):
            w.pack(side="left", padx=6)

        # ── Buttons ──
        btn_row = tk.Frame(self, bg=BG)
        btn_row.pack(anchor="w", padx=30, pady=14)
        AccentButton(btn_row, "▶  Run FL Simulation (MLP)", command=lambda: self._run("MLP"),
                     color="#2e6b4f").pack(side="left", padx=4)
        AccentButton(btn_row, "⏹  Stop", command=self._stop, color=DANGER).pack(side="left", padx=4)
        AccentButton(btn_row, "📊  History Plots", command=self._plots, color=CARD).pack(side="left", padx=4)

        self._stop_flag = False

    def _run(self, model_type):
        if self.app.processed_data is None:
            messagebox.showwarning("Preprocessing required", "Run preprocessing before federated training.")
            return

        rounds = max(1, int(self.fl_rounds.get()))
        self.prog_bar["maximum"] = rounds
        self.prog_bar["value"]   = 0
        self._stop_flag = False
        profile_name = "DNN" if model_type == "DNN" else "MLP"
        self.log(f"[Federated-{profile_name}] Starting  rounds={rounds}  clients={self.fl_clients.get()}"
             f"  epochs/round={self.fl_epochs.get()}  HE={self.he_scheme.get()}")
        self.set_status(f"Federated {profile_name} training…", running=True, color=WARNING)

        def _work():
            try:
                if self._stop_flag:
                    self.log("[Federated] ⏹  Stopped by user.")
                    self.set_status("Stopped", color=DANGER)
                    return

                fed_config = {
                    "rounds": int(self.fl_rounds.get()),
                    "local_epochs": int(self.fl_epochs.get()),
                    "model_type": model_type,
                    "use_flower": True,
                    "use_he": True,
                    "he_scheme": self.he_scheme.get(),
                    "strict_he": False,
                    "poly_modulus_degree": 8192,
                    "global_scale_exp": 40,
                    "stable_mode": False,
                    "hidden_layers": (
                        int(self.dnn_l1.get()),
                        int(self.dnn_l2.get()),
                        int(self.dnn_l3.get()),
                        int(self.dnn_l4.get()),
                    ),
                    "learning_rate": float(self.dnn_lr.get()),
                    "mlp_alpha": 0.0001,
                    "test_size": 0.2,
                    "random_state": int(self.random_seed.get()) if hasattr(self, "random_seed") else 42,
                }
                fed_result = train_federated_model(self.app.processed_data["client_data"], config=fed_config)
                fed_result["global_model"]["feature_names"] = self.app.processed_data["feature_names"]
                fed_result["global_model"]["feature_defaults"] = self.app.processed_data.get("feature_defaults", {})
                fed_result["global_model"]["scaler_x"] = self.app.processed_data.get("scaler_x")
                self.app.federated_model = fed_result["global_model"]
                self.app.federated_result = fed_result

                final_r2 = fed_result["summary"]["mean_client_r2"]
                final_mae = fed_result["summary"].get("history_mae", [float("nan")])[-1]
                self.round_lbl.config(text=f"{rounds} / {rounds}")
                self.prog_bar["value"] = rounds

                self.fed_r2.set(f"{final_r2:.4f}")
                self.fed_mae.set(f"{final_mae:.4f}" if np.isfinite(final_mae) else "N/A")
                self.mlp_r2.set(f"{fed_result['summary'].get('effective_model_type', 'MLPRegressor')}")

                self.log(
                    f"[Federated-{profile_name}] Complete ✓  rounds={fed_result['summary']['rounds']}  "
                    f"R²={final_r2:.4f}  framework={fed_result['summary'].get('framework', 'fedavg')}"
                )
                self.log(
                    f"[Federated-{profile_name}] Effective model: "
                    f"{fed_result['summary'].get('effective_model_type', model_type)}"
                )
                self.log(
                    f"[Federated-{profile_name}] HE requested={fed_result['summary'].get('he_requested', False)} "
                    f"enabled={fed_result['summary'].get('he_enabled', False)} "
                    f"scheme={fed_result['summary'].get('he_scheme', self.he_scheme.get())}"
                )
                he_note = fed_result["summary"].get("he_note")
                if he_note:
                    self.log(f"[Federated-{profile_name}] HE note: {he_note}")
                flower_err = fed_result["summary"].get("flower_import_error")
                if flower_err:
                    self.log(f"[Federated-{profile_name}] Flower fallback reason: {flower_err}")
                self.set_status(f"Federated {profile_name} done", color=SUCCESS)
            except Exception as exc:
                self.log(f"[Federated-{profile_name}] Failed: {exc}")
                self.set_status("Federated training failed", color=DANGER)
                messagebox.showerror("Federated Training Error", str(exc))

        threading.Thread(target=_work, daemon=True).start()

    def _stop(self):
        self._stop_flag = True

    def _plots(self):
        if self.app.federated_result is None:
            messagebox.showwarning("No data", "Run federated training before plotting history.")
            return

        try:
            from matplotlib.figure import Figure
        except Exception as exc:
            messagebox.showerror("Plot Error", f"Matplotlib is not available: {exc}")
            return

        summary = self.app.federated_result.get("summary", {})
        r2_hist = list(summary.get("history_r2", []))
        mae_hist = list(summary.get("history_mae", []))
        eval_y_true = np.asarray(summary.get("eval_y_true", []), dtype=float)
        eval_y_pred = np.asarray(summary.get("eval_y_pred", []), dtype=float)
        if not r2_hist:
            messagebox.showwarning("No history", "Federated history is empty.")
            return

        rounds = list(range(1, len(r2_hist) + 1))
        fig = Figure(figsize=(14.2, 4.8), dpi=100)
        ax1 = fig.add_subplot(1, 3, 1)
        ax2 = fig.add_subplot(1, 3, 2)
        ax3 = fig.add_subplot(1, 3, 3)
        fig.patch.set_facecolor(PLOT_BG)
        self.style_axis(ax1)
        self.style_axis(ax2)
        self.style_axis(ax3)

        ax1.plot(rounds, r2_hist, marker="o", color="#4fc3f7")
        ax1.set_title("Federated: R² Over Rounds", color=PLOT_TEXT)
        ax1.set_xlabel("Round", color=PLOT_TEXT)
        ax1.set_ylabel("R²", color=PLOT_TEXT)
        ax1.grid(alpha=0.25)

        if mae_hist:
            ax2.plot(rounds, mae_hist, marker="s", color="#43e97b")
        ax2.set_title("Federated: MAE Over Rounds", color=PLOT_TEXT)
        ax2.set_xlabel("Round", color=PLOT_TEXT)
        ax2.set_ylabel("MAE", color=PLOT_TEXT)
        ax2.grid(alpha=0.25)

        if eval_y_true.size > 0 and eval_y_pred.size > 0:
            ax3.scatter(eval_y_true, eval_y_pred, color="#f7c948", alpha=0.75, edgecolors="none")
            lo = float(min(np.min(eval_y_true), np.min(eval_y_pred)))
            hi = float(max(np.max(eval_y_true), np.max(eval_y_pred)))
            if hi <= lo:
                hi = lo + 1e-6
            ax3.plot([lo, hi], [lo, hi], linestyle="--", color="#c9ceda", linewidth=1)
            ax3.set_xlim(lo, hi)
            ax3.set_ylim(lo, hi)
        else:
            ax3.text(0.5, 0.5, "No eval predictions", ha="center", va="center", transform=ax3.transAxes, color=PLOT_TEXT)
        ax3.set_title("Federated: Actual vs Predicted SDS", color=PLOT_TEXT)
        ax3.set_xlabel("Actual SDS", color=PLOT_TEXT)
        ax3.set_ylabel("Predicted SDS", color=PLOT_TEXT)
        ax3.grid(alpha=0.25)

        fig.tight_layout()
        self.show_figure("Federated History Plots", fig)


# ═══════════════════════════════════════════════════════════════
# PAGE 4 — COMPARISON
# ═══════════════════════════════════════════════════════════════
class ComparisonPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self._build()

    def _build(self):
        tk.Label(self, text="📊  Model Comparison (Phase 4)", font=FONT_H1,
                 fg=TEXT, bg=BG).pack(anchor="w", padx=30, pady=(24, 4))
        SubLabel(self, text="Compare centralized vs federated model performance side-by-side.").pack(
            anchor="w", padx=30, pady=(0, 16))

        # ── Manual input ──
        inp_card = Card(self)
        inp_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(inp_card, "Enter / Override Metrics").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(inp_card).pack(fill="x", padx=16)
        inp_inner = tk.Frame(inp_card, bg=CARD)
        inp_inner.pack(fill="x", padx=16, pady=10)

        self.cen_r2  = tk.StringVar(value="")
        self.cen_mae = tk.StringVar(value="")
        self.fed_r2  = tk.StringVar(value="")
        self.fed_mae = tk.StringVar(value="")

        EntryRow(inp_inner, "Centralized R²",  self.cen_r2).pack(anchor="w", pady=3)
        EntryRow(inp_inner, "Centralized MAE", self.cen_mae).pack(anchor="w", pady=3)
        EntryRow(inp_inner, "Federated R²",    self.fed_r2).pack(anchor="w", pady=3)
        EntryRow(inp_inner, "Federated MAE",   self.fed_mae).pack(anchor="w", pady=3)

        # ── Table display ──
        tbl_card = Card(self)
        tbl_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(tbl_card, "Comparison Table").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(tbl_card).pack(fill="x", padx=16)

        cols = ("Metric", "Centralized", "Federated", "Δ (Fed − Cen)")
        self.tree = ttk.Treeview(tbl_card, columns=cols, show="headings", height=4)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=160, anchor="center")
        self.tree.pack(fill="x", padx=16, pady=10)

        style = ttk.Style()
        style.theme_use("default")
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL,
                        foreground=TEXT, rowheight=26)
        style.configure("Treeview.Heading", background=CARD, foreground=ACCENT,
                        font=FONT_H3)

        # ── Verdict ──
        self.verdict = tk.Label(self, text="", font=FONT_H2, fg=SUCCESS, bg=BG)
        self.verdict.pack(anchor="w", padx=30, pady=6)

        btn_row = tk.Frame(self, bg=BG)
        btn_row.pack(anchor="w", padx=30, pady=14)
        AccentButton(btn_row, "🔄  Generate Comparison", command=self._compare).pack(side="left", padx=4)
        AccentButton(btn_row, "📊  Bar Chart",           command=self._chart, color=CARD).pack(side="left", padx=4)

    def _compare(self):
        if self.app.centralized_result is not None and self.app.federated_result is not None:
            self.cen_r2.set(f"{self.app.centralized_result['best_metrics']['r2']:.4f}")
            self.cen_mae.set(f"{self.app.centralized_result['best_metrics']['mae']:.4f}")
            self.fed_r2.set(f"{self.app.federated_result['summary']['mean_client_r2']:.4f}")
            hist_mae = self.app.federated_result['summary'].get('history_mae', [])
            self.fed_mae.set(f"{hist_mae[-1]:.4f}" if hist_mae else "")

        try:
            cr2  = float(self.cen_r2.get())
            fr2  = float(self.fed_r2.get())
        except ValueError:
            messagebox.showwarning("Missing models", "Train centralized and federated models before comparison.")
            return

        cmae = self.cen_mae.get().strip() or "N/A"
        fmae = self.fed_mae.get().strip() or "N/A"

        for item in self.tree.get_children():
            self.tree.delete(item)

        def fmt(v): return f"{v:+.4f}" if abs(v) > 1e-9 else "0.0000"
        self.tree.insert("", "end", values=("R² Score", f"{cr2:.4f}", f"{fr2:.4f}", fmt(fr2 - cr2)))
        self.tree.insert("", "end", values=("MAE", str(cmae), str(fmae), "N/A"))

        if fr2 >= cr2:
            self.verdict.config(text="✅  Federated model matches or outperforms centralized on R².", fg=SUCCESS)
        else:
            self.verdict.config(text="ℹ️  Centralized model leads on R².", fg=ACCENT2)

        self.log(f"[Comparison] Centralized R²={cr2:.4f}  |  Federated R²={fr2:.4f}  |  Δ={fr2-cr2:+.4f}")

    def _chart(self):
        if self.app.centralized_result is None or self.app.federated_result is None:
            messagebox.showwarning("Missing models", "Train both centralized and federated models before plotting comparison.")
            return

        try:
            from matplotlib.figure import Figure
        except Exception as exc:
            messagebox.showerror("Plot Error", f"Matplotlib is not available: {exc}")
            return

        cen_r2 = float(self.app.centralized_result["best_metrics"]["r2"])
        cen_mae = float(self.app.centralized_result["best_metrics"]["mae"])
        fed_r2 = float(self.app.federated_result["summary"]["mean_client_r2"])
        hist_mae = self.app.federated_result["summary"].get("history_mae", [])
        fed_mae = float(hist_mae[-1]) if hist_mae else float("nan")

        metrics = ["R²", "MAE"]
        cen_vals = [cen_r2, cen_mae]
        fed_vals = [fed_r2, fed_mae]
        x = np.arange(len(metrics))
        width = 0.36

        fig = Figure(figsize=(8.8, 5.0), dpi=100)
        ax = fig.add_subplot(1, 1, 1)
        fig.patch.set_facecolor(PLOT_BG)
        self.style_axis(ax)

        b1 = ax.bar(x - width / 2, cen_vals, width, label="Centralized", color="#4fc3f7")
        b2 = ax.bar(x + width / 2, fed_vals, width, label="Federated", color="#43e97b")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_title("Centralized vs Federated", color=PLOT_TEXT)
        ax.set_xlabel("Metric", color=PLOT_TEXT)
        ax.set_ylabel("Metric Value", color=PLOT_TEXT)
        ax.grid(axis="y", alpha=0.25)
        legend = ax.legend()
        self.style_legend(legend)
        self.annotate_bars(ax, b1)
        self.annotate_bars(ax, b2)

        fig.tight_layout()
        self.show_figure("Comparison Bar Chart", fig)


# ═══════════════════════════════════════════════════════════════
# PAGE 5 — PREDICTION
# ═══════════════════════════════════════════════════════════════
class PredictionPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self._build()

    def _build(self):
        tk.Label(self, text="🔮  SDS Prediction", font=FONT_H1,
                 fg=TEXT, bg=BG).pack(anchor="w", padx=30, pady=(24, 4))
        SubLabel(self, text="Enter gene expression values and MNI coordinates to estimate Synaptic Density Score.").pack(
            anchor="w", padx=30, pady=(0, 16))

        # ── Gene input ──
        gene_card = Card(self)
        gene_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(gene_card, "Gene Expression Levels").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(gene_card).pack(fill="x", padx=16)
        gi = tk.Frame(gene_card, bg=CARD)
        gi.pack(fill="x", padx=16, pady=10)

        fields_g = [
            ("CAMK2A", "10.0"), ("GAP43", "13.0"), ("SNAP25", "12.0"),
            ("SYP",    "10.0"), ("SYT1",  "9.8"),  ("VAMP2", "10.5"),
        ]
        self.gene_vals = {}
        for i, (name, default) in enumerate(fields_g):
            v = tk.StringVar(value=default)
            self.gene_vals[name] = v
            EntryRow(gi, f"{name} Expression", v).grid(row=i // 2, column=i % 2, sticky="w", padx=20, pady=3)

        # ── MNI coordinates ──
        mni_card = Card(self)
        mni_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(mni_card, "MNI Coordinates").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(mni_card).pack(fill="x", padx=16)
        mi = tk.Frame(mni_card, bg=CARD)
        mi.pack(fill="x", padx=16, pady=10)

        self.mni_x = tk.StringVar(value="10.0")
        self.mni_y = tk.StringVar(value="-20.0")
        self.mni_z = tk.StringVar(value="30.0")
        EntryRow(mi, "MNI X", self.mni_x).grid(row=0, column=0, sticky="w", padx=20, pady=3)
        EntryRow(mi, "MNI Y", self.mni_y).grid(row=0, column=1, sticky="w", padx=20, pady=3)
        EntryRow(mi, "MNI Z", self.mni_z).grid(row=0, column=2, sticky="w", padx=20, pady=3)

        # ── Model selector ──
        sel_card = Card(self)
        sel_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(sel_card, "Model Selection").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(sel_card).pack(fill="x", padx=16)
        self.pred_model = tk.StringVar(value="MLPRegressor")
        ComboRow(sel_card, "Model to use",
                 self.pred_model,
                 ["MLPRegressor", "LinearRegression",
                "Ridge", "Lasso", "Federated DNN", "Federated MLP"]).pack(
            anchor="w", padx=16, pady=10)

        # ── Result display ──
        res_frame = tk.Frame(self, bg=BG)
        res_frame.pack(fill="x", padx=30, pady=10)
        self.sds_card   = MetricCard(res_frame, "Estimated SDS",         "—",   ACCENT)
        self.pctile_card = MetricCard(res_frame, "Population Percentile", "—%",  ACCENT2)
        self.status_card = MetricCard(res_frame, "Health Status",         "—",   WARNING)
        for w in (self.sds_card, self.pctile_card, self.status_card):
            w.pack(side="left", padx=6)

        self.interp_lbl = tk.Label(self, text="", font=FONT_BODY, fg=TEXT,
                                   bg=BG, wraplength=700, justify="left")
        self.interp_lbl.pack(anchor="w", padx=30)

        btn_row = tk.Frame(self, bg=BG)
        btn_row.pack(anchor="w", padx=30, pady=14)
        AccentButton(btn_row, "🔮  Predict SDS",  command=self._predict).pack(side="left", padx=4)
        AccentButton(btn_row, "🔄  Reset Fields", command=self._reset, color=CARD).pack(side="left", padx=4)

    def _predict(self):
        if self.app.processed_data is None:
            messagebox.showwarning("Preprocessing required", "Run preprocessing first.")
            return

        selected = self.pred_model.get()
        if selected.startswith("Federated"):
            if self.app.federated_model is None:
                messagebox.showwarning("Model required", "Train federated model before federated prediction.")
                return
            model_bundle = self.app.federated_model
        else:
            if self.app.centralized_model is None:
                messagebox.showwarning("Model required", "Train centralized model before prediction.")
                return
            central = self.app.centralized_model
            if selected in central.get("models", {}):
                model_bundle = {
                    "model": central["models"][selected],
                    "model_name": selected,
                    "feature_names": central.get("feature_names"),
                    "feature_defaults": central.get("feature_defaults", {}),
                    "scaler_x": central.get("scaler_x"),
                    "training_target": central.get("training_target"),
                }
            else:
                model_bundle = central

        try:
            vals = {k: float(v.get()) for k, v in self.gene_vals.items()}
            vals["mni_x"] = float(self.mni_x.get())
            vals["mni_y"] = float(self.mni_y.get())
            vals["mni_z"] = float(self.mni_z.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "All fields must be numeric.")
            return

        self.set_status("Running prediction…", running=True, color=WARNING)

        def _work():
            try:
                vals["feature_names"] = self.app.processed_data["feature_names"]
                result = predict_sds(model_bundle, vals)

                pctile = result["percentile"]
                status = result["classification"]
                if status.startswith("HIGH"):
                    color = SUCCESS
                    interp = "Higher synaptic density profile compared to training distribution."
                elif status.startswith("NORMAL"):
                    color = WARNING
                    interp = "Synaptic density is within typical population range."
                else:
                    color = DANGER
                    interp = "Lower synaptic density profile compared to training distribution."

                self.sds_card.set(f"{result['sds']:.4f}")
                self.sds_card.val_lbl.config(fg=color)
                self.pctile_card.set(f"{pctile:.1f}%" if pctile == pctile else "N/A")
                self.status_card.set(status)
                self.status_card.val_lbl.config(fg=color)
                self.interp_lbl.config(text=interp)

                self.log(f"[Prediction] Model={result['model_name']}")
                self.log(f"SDS={result['sds']:.4f}")
                self.log(f"Percentile={pctile:.1f}%" if pctile == pctile else "Percentile=N/A")
                self.log(f"Status={status}")
                self.set_status("Prediction complete", color=SUCCESS)
            except Exception as exc:
                self.log(f"[Prediction] Failed: {exc}")
                self.set_status("Prediction failed", color=DANGER)
                messagebox.showerror("Prediction Error", str(exc))

        threading.Thread(target=_work, daemon=True).start()

    def _reset(self):
        for v in self.gene_vals.values():
            v.set("")
        self.mni_x.set("")
        self.mni_y.set("")
        self.mni_z.set("")
        self.sds_card.set("—")
        self.pctile_card.set("—%")
        self.status_card.set("—")
        self.interp_lbl.config(text="")


# ═══════════════════════════════════════════════════════════════
# PAGE 6 — EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════
class ExplainPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self._build()

    def _build(self):
        tk.Label(self, text="🔍  Explainability (Phase 5)", font=FONT_H1,
                 fg=TEXT, bg=BG).pack(anchor="w", padx=30, pady=(24, 4))
        SubLabel(self, text="Permutation importance — global and per-client feature contributions.").pack(
            anchor="w", padx=30, pady=(0, 16))

        cfg_card = Card(self)
        cfg_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(cfg_card, "Configuration").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(cfg_card).pack(fill="x", padx=16)
        ci = tk.Frame(cfg_card, bg=CARD)
        ci.pack(fill="x", padx=16, pady=10)

        self.n_repeats = tk.IntVar(value=10)
        self.top_k     = tk.IntVar(value=5)
        SpinRow(ci, "Permutation repeats", self.n_repeats, 1, 100).pack(anchor="w", pady=3)
        SpinRow(ci, "Top-K features",      self.top_k,     1, 9).pack(anchor="w", pady=3)

        # ── Importance table ──
        tbl_card = Card(self)
        tbl_card.pack(fill="x", padx=30, pady=6)
        SectionLabel(tbl_card, "Global Feature Importance").pack(anchor="w", padx=16, pady=(12, 4))
        Separator(tbl_card).pack(fill="x", padx=16)

        cols = ("Rank", "Feature", "Importance", "Std Dev")
        self.tree = ttk.Treeview(tbl_card, columns=cols, show="headings", height=10)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=160, anchor="center")
        self.tree.pack(fill="x", padx=16, pady=10)

        btn_row = tk.Frame(self, bg=BG)
        btn_row.pack(anchor="w", padx=30, pady=14)
        AccentButton(btn_row, "▶  Compute Global Importance",  command=self._global).pack(side="left", padx=4)
        AccentButton(btn_row, "▶  Compute Client Importance",  command=self._client, color="#2e6b4f").pack(side="left", padx=4)
        AccentButton(btn_row, "📊  Heatmap",                   command=self._heatmap, color=CARD).pack(side="left", padx=4)

    def _global(self):
        if self.app.processed_data is None:
            messagebox.showwarning("Preprocessing required", "Run preprocessing first.")
            return
        model_bundle = self.app.centralized_model or self.app.federated_model
        if model_bundle is None:
            messagebox.showwarning("Model required", "Train a model before explainability.")
            return

        self.set_status("Computing permutation importance…", running=True, color=WARNING)

        def _work():
            try:
                explain = explain_model(model_bundle, self.app.processed_data["X"])
                top_k = max(1, int(self.top_k.get()))
                rows = explain["importance"][:top_k]

                for item in self.tree.get_children():
                    self.tree.delete(item)
                for rank, row in enumerate(rows, 1):
                    self.tree.insert(
                        "",
                        "end",
                        values=(rank, row["feature"], f"{row['importance']:.4f}", f"±{row['std']:.4f}"),
                    )

                self.log("[Explainability] Global importance computed  ✓")
                self.set_status("Done", color=SUCCESS)
            except Exception as exc:
                self.log(f"[Explainability] Failed: {exc}")
                self.set_status("Explainability failed", color=DANGER)
                messagebox.showerror("Explainability Error", str(exc))

        threading.Thread(target=_work, daemon=True).start()

    def _client(self):
        if self.app.processed_data is None or self.app.centralized_model is None:
            messagebox.showwarning("Centralized model required", "Train centralized model before per-client explainability.")
            return

        self.set_status("Computing per-client importance…", running=True, color=WARNING)
        def _work():
            try:
                from matplotlib.figure import Figure

                top_k = max(1, int(self.top_k.get()))
                plotted = 0
                for client in self.app.processed_data["client_data"]:
                    if len(client["y"]) < 5:
                        continue
                    exp = explain_model(self.app.centralized_model, client["X"])

                    # Use absolute impact to select strongest contributors, then plot signed values.
                    ranked = sorted(
                        exp["importance"],
                        key=lambda row: abs(float(row["importance"])),
                        reverse=True,
                    )[:top_k]
                    ranked = sorted(ranked, key=lambda row: float(row["importance"]))

                    features = [row["feature"] for row in ranked]
                    values = [float(row["importance"]) for row in ranked]
                    colors = ["#2e86c1" if v >= 0 else "#d35454" for v in values]

                    fig = Figure(figsize=(8.8, 5.2), dpi=100)
                    ax = fig.add_subplot(1, 1, 1)
                    fig.patch.set_facecolor(PLOT_BG)
                    self.style_axis(ax)

                    ax.barh(features, values, color=colors)
                    ax.axvline(0.0, color="#c9ceda", linewidth=1)
                    ax.set_title(f"Client {client['client_id']}: Top {top_k} SDS-Contributing Features", color=PLOT_TEXT)
                    ax.set_xlabel("Permutation Importance", color=PLOT_TEXT)
                    ax.grid(axis="x", alpha=0.25)
                    fig.tight_layout()

                    self.after(0, lambda f=fig, cid=client["client_id"]: self.show_figure(f"Client {cid} Feature Importance", f))
                    self.after(0, lambda cid=client["client_id"], ft=features[-1]: self.log(f"  Client {cid}: Top feature -> {ft}"))
                    plotted += 1

                if plotted == 0:
                    raise ValueError("No clients with enough samples (minimum 5) for client-level importance.")

                self.after(0, lambda: self.log(f"[Explainability] Client importance plots generated  ✓  clients={plotted}"))
                self.after(0, lambda: self.set_status("Done", color=SUCCESS))
            except Exception as exc:
                self.after(0, lambda: self.log(f"[Explainability] Failed: {exc}"))
                self.after(0, lambda: self.set_status("Explainability failed", color=DANGER))
                self.after(0, lambda: messagebox.showerror("Explainability Error", str(exc)))
        threading.Thread(target=_work, daemon=True).start()

    def _heatmap(self):
        if self.app.processed_data is None:
            messagebox.showwarning("Preprocessing required", "Run preprocessing first.")
            return

        model_bundle = self.app.centralized_model or self.app.federated_model
        if model_bundle is None:
            messagebox.showwarning("Model required", "Train a model before generating the heatmap.")
            return

        client_data = self.app.processed_data.get("client_data", [])
        feature_names = self.app.processed_data.get("feature_names", [])
        if not client_data or not feature_names:
            messagebox.showwarning("No data", "No client feature data available for heatmap.")
            return

        self.set_status("Computing client heatmap…", running=True, color=WARNING)

        def _work():
            try:
                from matplotlib.figure import Figure

                matrix_rows = []
                client_labels = []

                for client in client_data:
                    if len(client.get("y", [])) < 5:
                        continue
                    exp = explain_model(model_bundle, client["X"])
                    imp_map = {row["feature"]: row["importance"] for row in exp["importance"]}
                    matrix_rows.append([float(imp_map.get(f, 0.0)) for f in feature_names])
                    client_labels.append(str(client.get("client_id", "client")))

                if not matrix_rows:
                    raise ValueError("Not enough client samples to compute heatmap (need at least one client with >= 5 rows).")

                matrix = np.asarray(matrix_rows, dtype=float)
                vmax = float(np.max(np.abs(matrix)))
                if vmax <= 0:
                    vmax = 1e-6

                fig = Figure(figsize=(11.2, 5.6), dpi=100)
                ax = fig.add_subplot(1, 1, 1)
                fig.patch.set_facecolor(PLOT_BG)
                self.style_axis(ax)

                im = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
                ax.set_title("Client x Feature Permutation Importance", color=PLOT_TEXT)
                ax.set_xlabel("Features", color=PLOT_TEXT)
                ax.set_ylabel("Clients", color=PLOT_TEXT)
                ax.set_xticks(np.arange(len(feature_names)))
                ax.set_xticklabels(feature_names, rotation=35, ha="right")
                ax.set_yticks(np.arange(len(client_labels)))
                ax.set_yticklabels(client_labels)

                cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
                cbar.set_label("Importance", color=PLOT_TEXT)
                self.style_colorbar(cbar)
                fig.tight_layout()

                self.after(0, lambda: self.show_figure("Client Feature Heatmap", fig))
                self.after(0, lambda: self.log(f"[Explainability] Heatmap generated  ✓  clients={len(client_labels)}  features={len(feature_names)}"))
                self.after(0, lambda: self.set_status("Done", color=SUCCESS))
            except Exception as exc:
                self.after(0, lambda: self.log(f"[Explainability] Heatmap failed: {exc}"))
                self.after(0, lambda: self.set_status("Explainability failed", color=DANGER))
                self.after(0, lambda: messagebox.showerror("Heatmap Error", str(exc)))

        threading.Thread(target=_work, daemon=True).start()


# ═══════════════════════════════════════════════════════════════
# SIDEBAR NAV
# ═══════════════════════════════════════════════════════════════
class NavButton(tk.Button):
    def __init__(self, parent, text, icon, command, **kw):
        self._text = text
        super().__init__(parent,
                         text=f" {icon}  {text}",
                         command=command,
                         font=("Segoe UI", 10, "bold"),
                         fg=SUBTEXT, bg=PANEL, relief="flat", anchor="w",
                         padx=14, pady=10, bd=0,
                         activebackground=CARD, activeforeground=ACCENT,
                         cursor="hand2", **kw)

    def select(self):
        self.config(fg=ACCENT, bg=CARD)

    def deselect(self):
        self.config(fg=SUBTEXT, bg=PANEL)


# ═══════════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════════
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NeuroFL  —  Synaptic Density Prediction")
        self.geometry("1150x820")
        self.minsize(900, 700)
        self.configure(bg=BG)

        # Shared app state across pages.
        self.processed_data = None
        self.centralized_model = None
        self.federated_model = None
        self.centralized_result = None
        self.federated_result = None

        # ttk style fix for spinboxes / comboboxes
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("TCombobox", fieldbackground=PANEL, background=PANEL,
                        foreground=TEXT, selectbackground=ACCENT)
        style.configure("TSpinbox", fieldbackground=PANEL, background=PANEL,
                        foreground=TEXT)
        style.configure("TProgressbar", troughcolor=BORDER,
                        background=ACCENT, thickness=6)

        self._build_layout()
        self._show_page(0)

    def _on_page_host_configure(self, _event=None):
        self._page_canvas.configure(scrollregion=self._page_canvas.bbox("all"))

    def _on_page_canvas_configure(self, event):
        self._page_canvas.itemconfig(self._page_window, width=event.width)

    def _bind_page_wheel(self, _event=None):
        self._page_canvas.bind_all("<MouseWheel>", self._on_page_mousewheel)

    def _unbind_page_wheel(self, _event=None):
        self._page_canvas.unbind_all("<MouseWheel>")

    def _on_page_mousewheel(self, event):
        # Windows mouse wheel delta is in steps of 120.
        delta = int(-event.delta / 120)
        self._page_canvas.yview_scroll(delta, "units")

    # ── Layout ──
    def _build_layout(self):
        # Top header
        header = tk.Frame(self, bg=PANEL, height=56)
        header.pack(fill="x")
        header.pack_propagate(False)

        tk.Label(header, text="🧠", font=("Segoe UI", 22), bg=PANEL, fg=ACCENT).pack(side="left", padx=(18, 4))
        tk.Label(header, text="NeuroFL", font=("Segoe UI", 16, "bold"), bg=PANEL, fg=TEXT).pack(side="left")
        tk.Label(header, text="Federated Synaptic Density Estimation Suite",
                 font=("Segoe UI", 10), bg=PANEL, fg=SUBTEXT).pack(side="left", padx=12)

        tk.Label(header, text="2025-26CS32", font=FONT_SMALL,
                 bg=PANEL, fg=SUBTEXT).pack(side="right", padx=14)

        Separator(self).pack(fill="x")

        # Body row
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        # Sidebar
        sidebar = tk.Frame(body, bg=PANEL, width=200)
        sidebar.pack(fill="y", side="left")
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="NAVIGATION", font=("Segoe UI", 8, "bold"),
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(18, 4))

        nav_items = [
            ("Data & Preprocessing", "📂"),
            ("Centralized Training",  "🧠"),
            ("Federated Training",    "🔒"),
            ("Model Comparison",      "📊"),
            ("SDS Prediction",        "🔮"),
            ("Explainability",        "🔍"),
        ]
        self._nav_btns = []
        for i, (label, icon) in enumerate(nav_items):
            btn = NavButton(sidebar, label, icon, command=lambda i=i: self._show_page(i))
            btn.pack(fill="x")
            self._nav_btns.append(btn)

        Separator(sidebar).pack(fill="x", pady=8)
        SubLabel(sidebar, text="  Phase mapping:").pack(anchor="w", padx=12)
        SubLabel(sidebar, text="  Ph1 → Centralized").pack(anchor="w", padx=12)
        SubLabel(sidebar, text="  Ph2–3 → Federated + HE").pack(anchor="w", padx=12)
        SubLabel(sidebar, text="  Ph4 → Comparison").pack(anchor="w", padx=12)
        SubLabel(sidebar, text="  Ph5 → XAI").pack(anchor="w", padx=12)

        # Page container (scrollable)
        self._page_container = tk.Frame(body, bg=BG)
        self._page_container.pack(fill="both", expand=True, side="left")

        self._page_canvas = tk.Canvas(
            self._page_container,
            bg=BG,
            highlightthickness=0,
            bd=0,
        )
        self._page_scroll = ttk.Scrollbar(
            self._page_container,
            orient="vertical",
            command=self._page_canvas.yview,
        )
        self._page_canvas.configure(yscrollcommand=self._page_scroll.set)

        self._page_scroll.pack(side="right", fill="y")
        self._page_canvas.pack(side="left", fill="both", expand=True)

        self._page_host = tk.Frame(self._page_canvas, bg=BG)
        self._page_window = self._page_canvas.create_window((0, 0), window=self._page_host, anchor="nw")

        self._page_host.bind("<Configure>", self._on_page_host_configure)
        self._page_canvas.bind("<Configure>", self._on_page_canvas_configure)
        self._page_canvas.bind("<Enter>", self._bind_page_wheel)
        self._page_canvas.bind("<Leave>", self._unbind_page_wheel)

        # Console (collapsible)
        console_frame = tk.Frame(body, bg=PANEL, width=340)
        console_frame.pack(fill="y", side="right")
        console_frame.pack_propagate(False)

        tk.Label(console_frame, text="CONSOLE", font=("Segoe UI", 8, "bold"),
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=10, pady=(12, 2))
        self.console = Console(console_frame)
        self.console.pack(fill="both", expand=True, padx=4, pady=4)
        self.console.log("NeuroFL GUI initialised. Select a page to begin.")
        self.console.log(f"Pipeline backend version: {PIPELINE_VERSION}")

        # Status bar
        self.status = StatusBar(self)
        self.status.pack(fill="x", side="bottom")

        # Build pages
        self._pages = [
            DataPage(self._page_host, self),
            CentralizedPage(self._page_host, self),
            FederatedPage(self._page_host, self),
            ComparisonPage(self._page_host, self),
            PredictionPage(self._page_host, self),
            ExplainPage(self._page_host, self),
        ]

    def _show_page(self, idx):
        for p in self._pages:
            p.pack_forget()
        for b in self._nav_btns:
            b.deselect()
        self._pages[idx].pack(fill="both", expand=True)
        self._page_canvas.yview_moveto(0)
        self._nav_btns[idx].select()


# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()