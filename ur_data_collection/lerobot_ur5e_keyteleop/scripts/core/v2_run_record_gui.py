#!/usr/bin/env python3
"""
run_record_gui.py — Tkinter GUI for LeRobot UR5e Dataset Recording
====================================================================
Replaces the pynput keyboard listener (broken on Wayland) with
window-local key bindings and log-driven reactive state machine.

Run:
    cd /home/adminc/lerobot/ur_data_collection/lerobot_ur5e_keyteleop
    python scripts/core/run_record_gui.py

Controls (keyboard or button):
    Space       → Start recording current episode
    Right (→)   → Save episode & advance
    Left  (←)   → Discard & re-record episode
    Escape      → Stop session & finalize dataset
"""

import sys
import yaml
import logging
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox

# ── Ensure the script can find the local packages ──────────────────────────
_SCRIPTS_DIR = Path(__file__).resolve().parents[1]   # scripts/
_PKG_DIR     = Path(__file__).resolve().parents[3]   # lerobot_ur5e_keyteleop/
sys.path.insert(0, str(_SCRIPTS_DIR))
sys.path.insert(0, str(_PKG_DIR))

from core.run_record import RecordConfig, run_record   # noqa: E402


# ────────────────────────────────────────────────────────────────────────────
# Logging → GUI bridge & Parser
# ────────────────────────────────────────────────────────────────────────────

class _GUILogHandler(logging.Handler):
    """Forwards log records to a Tkinter widget and reactive-updates GUI state."""

    def __init__(self, text_widget: scrolledtext.ScrolledText, gui_app):
        super().__init__()
        self._widget = text_widget
        self._app = gui_app

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        try:
            self._widget.after(0, self._process_log_line, msg)
        except Exception:
            pass  # widget already destroyed

    def _process_log_line(self, msg: str) -> None:
        # 1. Write line to the text frame
        self._widget.configure(state="normal")
        self._widget.insert("end", msg + "\n")
        self._widget.see("end")
        self._widget.configure(state="disabled")

        # 2. Parse LeRobot logs to accurately mirror loop/hardware reality
        if "Recording episode" in msg:
            # Matches: "====== [RECORD] Recording episode 5 of 150 ======"
            try:
                parts = msg.split("Recording episode")[1].strip().split()
                current_ep = parts[0]
                total_ep = parts[2]
                self._app.update_episode_ui(current_ep, total_ep)
                self._app.force_state(self._app.STATE_RECORDING)
            except Exception:
                pass

        elif "Press Record (Space) to start episode" in msg:
            self._app.force_state(self._app.STATE_READY)

        elif "Use keyboard teleoperation" in msg or "Automatically resetting" in msg or "Re-recording episode" in msg:
            self._app.force_state(self._app.STATE_BUSY)


# ────────────────────────────────────────────────────────────────────────────
# GUI Application
# ────────────────────────────────────────────────────────────────────────────

class RecordGUI:
    """
    Reactive state machine driven by backend logging:
      Idle       → only [Initialize] active
      Busy       → All buttons disabled (waiting on background hardware reset/processing)
      Ready      → [Record] + [Stop] active
      Recording  → [Save/Next] + [Re-record] + [Stop] active
    """

    # GUI state constants
    STATE_IDLE      = "idle"
    STATE_BUSY      = "busy"
    STATE_READY     = "ready"
    STATE_RECORDING = "recording"

    def __init__(self, root: tk.Tk, cfg_path: Path):
        self.root     = root
        self.cfg_path = cfg_path
        self._state   = self.STATE_IDLE
        self._worker  = None

        # Shared LeRobot events dict — injected into run_record()
        self.events: dict = {
            "start_recording":   False,
            "exit_early":        False,
            "rerecord_episode":  False,
            "stop_recording":    False,
        }

        self._episode_count = 0
        self._num_episodes  = 0

        self._build_ui()
        self._bind_keys()
        self._setup_logging()
        self._load_cfg_preview()

    # ── UI construction ─────────────────────────────────────────────────────

    def _build_ui(self):
        self.root.title("🤖 LeRobot UR5e Dataset Recorder")
        self.root.geometry("860x640")
        self.root.resizable(True, True)
        self.root.configure(bg="#1e1e2e")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#1e1e2e")
        style.configure("TLabelframe", background="#1e1e2e", foreground="#cdd6f4")
        style.configure("TLabelframe.Label", background="#1e1e2e", foreground="#cdd6f4",
                        font=("Segoe UI", 10, "bold"))
        style.configure("TLabel", background="#1e1e2e", foreground="#cdd6f4")
        style.configure("TButton", font=("Segoe UI", 10), padding=6)
        style.map("TButton",
                  foreground=[("disabled", "#585b70"), ("active", "#cdd6f4")],
                  background=[("disabled", "#313244"), ("active", "#45475a")])

        # ── Config preview panel ─────────────────────────────────────────
        cfg_frame = ttk.LabelFrame(self.root, text=" Session Configuration ", padding=8)
        cfg_frame.pack(fill="x", padx=14, pady=(12, 4))

        self._cfg_label = ttk.Label(
            cfg_frame,
            text="Loading cfg.yaml…",
            font=("Consolas", 9),
            foreground="#a6e3a1",
        )
        self._cfg_label.pack(anchor="w")

        # ── Status bar ──────────────────────────────────────────────────
        status_frame = ttk.Frame(self.root, padding=(14, 4))
        status_frame.pack(fill="x")

        self._status_var = tk.StringVar(value="● IDLE")
        self._status_label = tk.Label(
            status_frame,
            textvariable=self._status_var,
            font=("Segoe UI", 13, "bold"),
            fg="#f38ba8",
            bg="#1e1e2e",
            anchor="w",
        )
        self._status_label.pack(side="left")

        self._ep_var = tk.StringVar(value="Episode 0 / ?")
        tk.Label(
            status_frame,
            textvariable=self._ep_var,
            font=("Segoe UI", 11),
            fg="#89dceb",
            bg="#1e1e2e",
        ).pack(side="right")

        # ── Control buttons ─────────────────────────────────────────────
        btn_frame = ttk.LabelFrame(self.root, text=" Controls ", padding=10)
        btn_frame.pack(fill="x", padx=14, pady=4)

        self._btn_init = self._make_btn(
            btn_frame, "⚡  Initialize Robot", self._on_initialize, col=0,
            active_bg="#313244", active_fg="#a6e3a1",
        )
        self._btn_record = self._make_btn(
            btn_frame, "⏺  Record  [Space]", self._on_record, col=1,
            active_bg="#313244", active_fg="#f38ba8",
        )
        self._btn_save = self._make_btn(
            btn_frame, "⏩  Save / Next  [→]", self._on_save, col=2,
            active_bg="#313244", active_fg="#a6e3a1",
        )
        self._btn_rerecord = self._make_btn(
            btn_frame, "🔄  Re-record  [←]", self._on_rerecord, col=3,
            active_bg="#313244", active_fg="#fab387",
        )
        self._btn_stop = self._make_btn(
            btn_frame, "⏹  Stop  [Esc]", self._on_stop, col=4,
            active_bg="#313244", active_fg="#f38ba8",
        )
        for c in range(5):
            btn_frame.columnconfigure(c, weight=1)

        # ── Live log ────────────────────────────────────────────────────
        log_frame = ttk.LabelFrame(self.root, text=" Console ", padding=6)
        log_frame.pack(fill="both", expand=True, padx=14, pady=(4, 12))

        self._log = scrolledtext.ScrolledText(
            log_frame,
            wrap="word",
            state="disabled",
            bg="#181825",
            fg="#cdd6f4",
            insertbackground="#cdd6f4",
            font=("Consolas", 9),
            relief="flat",
        )
        self._log.pack(fill="both", expand=True)

        self._apply_state(self.STATE_IDLE)

    def _make_btn(self, parent, text, cmd, col, active_bg, active_fg):
        b = tk.Button(
            parent,
            text=text,
            command=cmd,
            font=("Segoe UI", 10),
            padx=8, pady=6,
            relief="flat",
            bd=0,
            cursor="hand2",
            bg="#313244",
            fg="#cdd6f4",
            activebackground=active_bg,
            activeforeground=active_fg,
            disabledforeground="#585b70",
        )
        b.grid(row=0, column=col, padx=4, pady=4, sticky="ew")
        return b

    # ── Key bindings ────────────────────────────────────────────────────────

    def _bind_keys(self):
        """Bind window local keys (Wayland-compliant)."""
        self.root.bind("<space>",   lambda _: self._on_record()   if self._state == self.STATE_READY     else None)
        self.root.bind("<Right>",   lambda _: self._on_save()     if self._state == self.STATE_RECORDING else None)
        self.root.bind("<Left>",    lambda _: self._on_rerecord() if self._state == self.STATE_RECORDING else None)
        self.root.bind("<Escape>",  lambda _: self._on_stop()     if self._state in (self.STATE_READY, self.STATE_RECORDING) else None)
        self.root.focus_set()

    # ── Logging setup ───────────────────────────────────────────────────────

    def _setup_logging(self):
        handler = _GUILogHandler(self._log, self)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.INFO)

    # ── Config preview ──────────────────────────────────────────────────────

    def _load_cfg_preview(self):
        try:
            with open(self.cfg_path, "r") as f:
                cfg = yaml.safe_load(f)
            r = cfg["record"]
            task   = r.get("task", {}).get("description", "N/A")
            repo   = r.get("repo_id", "N/A")
            fps    = r.get("fps", "N/A")
            n_ep   = r.get("task", {}).get("num_episodes", "?")
            ip     = r.get("robot", {}).get("ip", "N/A")
            mode   = r.get("teleop", {}).get("mode", "keyboard")
            self._num_episodes = int(n_ep) if str(n_ep).isdigit() else 0
            self._ep_var.set(f"Episode 0 / {n_ep}")
            self._cfg_label.configure(
                text=(
                    f"repo: {repo}   |   task: {task}   |   "
                    f"fps: {fps}   |   episodes: {n_ep}   |   "
                    f"robot: {ip}   |   mode: {mode}"
                )
            )
        except Exception as e:
            self._cfg_label.configure(text=f"⚠ Could not load cfg.yaml: {e}", foreground="#f38ba8")
            logging.warning(f"[GUI] cfg.yaml load error: {e}")

    # ── State machine managers ──────────────────────────────────────────────

    def _apply_state(self, state: str):
        self._state = state
        is_idle      = state == self.STATE_IDLE
        is_ready     = state == self.STATE_READY
        is_recording = state == self.STATE_RECORDING
        is_busy      = state == self.STATE_BUSY

        def _state_btn(btn, enabled: bool):
            btn.configure(state="normal" if enabled else "disabled")

        _state_btn(self._btn_init,     is_idle)
        _state_btn(self._btn_record,   is_ready)
        _state_btn(self._btn_save,     is_recording)
        _state_btn(self._btn_rerecord, is_recording)
        _state_btn(self._btn_stop,     is_ready or is_recording or is_busy)

        colors = {
            self.STATE_IDLE:      ("● IDLE",        "#585b70"),
            self.STATE_BUSY:      ("⏳ PROCESSING",  "#fab387"),
            self.STATE_READY:     ("● READY",       "#a6e3a1"),
            self.STATE_RECORDING: ("● RECORDING",   "#f38ba8"),
        }
        label, color = colors[state]
        self._status_var.set(label)
        self._status_label.configure(fg=color)

    def force_state(self, state: str):
        """Allows log-parser thread to switch application UI state."""
        self.root.after(0, self._apply_state, state)

    def update_episode_ui(self, current: str, total: str):
        """Allows log-parser thread to increment and synchronize the counter."""
        self._episode_count = int(current)
        self._num_episodes = int(total)
        self.root.after(0, self._ep_var.set, f"Episode {current} / {total}")

    # ── Button handlers ─────────────────────────────────────────────────────

    def _on_initialize(self):
        self._log_gui("⚡ Initializing robot — connecting RTDE and cameras…")
        self._apply_state(self.STATE_IDLE)
        self._btn_init.configure(state="disabled")

        def _worker():
            try:
                with open(self.cfg_path, "r") as f:
                    cfg = yaml.safe_load(f)
                record_cfg = RecordConfig(cfg["record"])
                
                for k in self.events:
                    self.events[k] = False

                self._log_gui("[GUI] Configuration loaded. Launching recording pipeline…")
                # Pipeline will output an expected string to switch this into READY state
                run_record(record_cfg, external_events=self.events)

            except Exception as e:
                self.root.after(0, self._log_gui, f"❌ Error: {e}")
                logging.exception("[GUI] Pipeline error")
            finally:
                self.root.after(0, self._apply_state, self.STATE_IDLE)
                self.root.after(0, self._log_gui, "Session ended.")

        self._worker = threading.Thread(target=_worker, daemon=True)
        self._worker.start()

    def _on_record(self):
        if self._state != self.STATE_READY:
            return
        self._log_gui("⏺ Record request sent…")
        self.events["start_recording"] = True
        # State switches automatically when LeRobot prints "[RECORD]"

    def _on_save(self):
        if self._state != self.STATE_RECORDING:
            return
        self._log_gui("⏩ Save request sent — finishing episode…")
        self._set_state_busy_local()
        self.events["exit_early"] = True

    def _on_rerecord(self):
        if self._state != self.STATE_RECORDING:
            return
        self._log_gui("🔄 Re-record request sent — discarding buffer…")
        self._set_state_busy_local()
        self.events["rerecord_episode"] = True
        self.events["exit_early"]       = True

    def _on_stop(self):
        if self._state not in (self.STATE_READY, self.STATE_RECORDING, self.STATE_BUSY):
            return
        if not messagebox.askyesno(
            "Stop Recording",
            "Stop the session and finalize the dataset?\n\nCurrent episode buffer will be discarded.",
            parent=self.root,
        ):
            return
        self._log_gui("⏹ Stopping session — finalizing dataset…")
        self.events["stop_recording"] = True
        self.events["exit_early"]     = True
        self._apply_state(self.STATE_IDLE)

    def _set_state_busy_local(self):
        self._apply_state(self.STATE_BUSY)

    # ── Log helper ──────────────────────────────────────────────────────────

    def _log_gui(self, msg: str):
        self._log.configure(state="normal")
        self._log.insert("end", f"[GUI] {msg}\n")
        self._log.see("end")
        self._log.configure(state="disabled")


# ────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────

def main():
    cfg_path = Path(__file__).parents[1] / "config" / "cfg.yaml"
    if not cfg_path.exists():
        print(f"❌  cfg.yaml not found at: {cfg_path}")
        sys.exit(1)

    root = tk.Tk()
    app  = RecordGUI(root, cfg_path)

    def _on_close():
        if app._state != RecordGUI.STATE_IDLE:
            if not messagebox.askyesno("Exit", "Recording session active. Exit anyway?", parent=root):
                return
            app.events["stop_recording"] = True
            app.events["exit_early"]     = True
        root.after(300, root.destroy)

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
