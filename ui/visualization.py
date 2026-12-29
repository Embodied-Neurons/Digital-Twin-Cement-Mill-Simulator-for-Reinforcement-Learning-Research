"""Displays simulation setup, live stepping, and playback."""
import math
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle
from model.parameters import DEFAULT_INPUTS, Inputs, Scenario
from model.simulation import MillSimulation
from rl.agent_demo import AgentRun, SCENARIO_LABELS, saved_models


COLORS = dict(feed="#526778", transfer="#168d98", discharge="#168d98",
              product="#258354", recycle="#cc7930", text="#243747")
MANUAL = "Manual control"


class ParameterWindow:
    """Pobiera i sprawdza parametry symulacji w formularzu."""

    def __init__(self, feed=None, rpm=None, hardness=1, minutes=120, gas_flow=None, *, enable_agent=False):
        self.root = tk.Tk()
        self.root.title("Cement mill — settings")
        self.root.resizable(False, False)
        self.selection = None
        self.enable_agent = enable_agent
        self.initial = (DEFAULT_INPUTS.feed_tph if feed is None else feed,
                        DEFAULT_INPUTS.separator_rpm if rpm is None else rpm, hardness, minutes,
                        DEFAULT_INPUTS.gas_flow_nm3_h if gas_flow is None else gas_flow)
        body = ttk.Frame(self.root, padding=24)
        body.grid()
        ttk.Label(body, text="Simulation settings", font=("Segoe UI", 15, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        ttk.Label(body, text="Adjust the settings or select Run.").grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(0, 18))
        self.values, self.entries = [], []
        fields = (("Feed", "t/h · 0–200"), ("Separator speed", "rpm · 500–1800"),
                  ("Grinding resistance", "0.5–2 · 1 = reference"), ("Duration", "min · at least 1"),
                  ("Mill outlet gas flow", "Nm³/h · 5000–30000"))
        for row, ((label, unit), value) in enumerate(zip(fields, self.initial), start=2):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", padx=(0, 18), pady=7)
            variable = tk.StringVar(value=f"{value:g}")
            entry = ttk.Entry(body, textvariable=variable, width=14)
            entry.grid(row=row, column=1, padx=(0, 12), pady=7)
            ttk.Label(body, text=unit).grid(row=row, column=2, sticky="w", pady=7)
            self.values.append(variable)
            self.entries.append(entry)
        row = 7
        if enable_agent:
            self.models = saved_models()
            self.model = tk.StringVar(value=MANUAL)
            ttk.Label(body, text="Control mode").grid(row=row, column=0, sticky="w", pady=7)
            self.model_box = ttk.Combobox(body, textvariable=self.model, state="readonly",
                                         values=(MANUAL, *self.models), width=44)
            self.model_box.grid(row=row, column=1, sticky="ew", padx=(0, 12))
            ttk.Button(body, text="Choose model…", command=self.choose_model).grid(row=row, column=2, sticky="w")
            row += 1
            ttk.Label(body, text="Grinding resistance scenario").grid(row=row, column=0, sticky="w", pady=7)
            self.scenario = tk.StringVar(value=SCENARIO_LABELS["step_changes"])
            self.scenario_box = ttk.Combobox(body, textvariable=self.scenario, state="disabled",
                                            values=tuple(SCENARIO_LABELS.values()))
            self.scenario_box.grid(row=row, column=1, sticky="ew", padx=(0, 12))
            self.model_box.bind("<<ComboboxSelected>>", lambda event: self.update_model_mode())
            row += 1
        self.error = tk.StringVar()
        ttk.Label(body, textvariable=self.error, foreground="#b52828", wraplength=640).grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(8, 12))
        buttons = ttk.Frame(body)
        buttons.grid(row=row + 1, column=0, columnspan=3, sticky="ew")
        ttk.Button(buttons, text="Restore defaults", command=self.defaults).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Cancel", command=self.root.destroy).pack(side=tk.RIGHT, padx=(8, 0))
        self.run_button = ttk.Button(buttons, text="Run", command=self.submit)
        self.run_button.pack(side=tk.RIGHT)
        self.root.bind("<Return>", lambda event: self.submit())
        self.root.bind("<Escape>", lambda event: self.root.destroy())
        self.entries[0].focus_set()
        self.entries[0].selection_range(0, tk.END)

    def choose_model(self):
        from pathlib import Path
        from tkinter import filedialog

        selected = filedialog.askopenfilename(parent=self.root, title="Select a saved PPO model",
                                              filetypes=(("PPO models", "*.zip"),))
        if selected:
            path = Path(selected).resolve()
            label = next((name for name, model in self.models.items() if model == path), selected)
            self.models[label] = path
            self.model_box.configure(values=(MANUAL, *self.models))
            self.model.set(label)
            self.update_model_mode()

    def update_model_mode(self):
        self.scenario_box.configure(state="disabled" if self.model.get() == MANUAL else "readonly")
        self.error.set("")

    def defaults(self):
        self.initial = (DEFAULT_INPUTS.feed_tph, DEFAULT_INPUTS.separator_rpm, DEFAULT_INPUTS.hardness, 120,
                        DEFAULT_INPUTS.gas_flow_nm3_h)
        for variable, value in zip(self.values, self.initial):
            variable.set(f"{value:g}")
        if self.enable_agent:
            self.model.set(MANUAL)
            self.scenario.set(SCENARIO_LABELS["step_changes"])
            self.update_model_mode()
        self.error.set("")

    def submit(self):
        try:
            values = tuple(float(variable.get().strip().replace(",", "."))
                           if variable.get().strip() else default
                           for variable, default in zip(self.values, self.initial))
        except ValueError:
            self.error.set("Enter numbers using a decimal point or comma.")
            return
        try:
            inputs = Inputs(*values[:3], gas_flow_nm3_h=values[4])
            Scenario(before=inputs, after=inputs, duration_min=values[3],
                     step_min=0, start_empty=True)
            model = self.models.get(self.model.get()) if self.enable_agent else None
            if model is not None and int(values[3]) != values[3]:
                raise ValueError("PPO mode requires a duration in whole minutes.")
        except ValueError as error:
            message = str(error).replace("feed_tph", "Feed").replace(
                "separator_rpm", "Separator speed").replace("hardness", "Grinding resistance").replace(
                "gas_flow_nm3_h", "Mill outlet gas flow")
            self.error.set(message)
            return
        if self.enable_agent:
            scenario = next(key for key, title in SCENARIO_LABELS.items() if title == self.scenario.get())
            self.selection = (*values, model, scenario)
        else:
            self.selection = values
        self.root.destroy()


def ask_parameters(feed=None, rpm=None, hardness=1, minutes=120, gas_flow=None, *, enable_agent=False):
    window = ParameterWindow(feed, rpm, hardness, minutes, gas_flow, enable_agent=enable_agent)
    window.root.mainloop()
    return window.selection


class ProcessFigure:
    """Rysuje schemat procesu, bieżące wartości i wykresy."""

    def __init__(self, result, *, end_min=None, live=False, control=None):
        self.result = result
        self.s = {key: np.asarray(value) for key, value in result.series.items()}
        self.times = self.s["time_min"]
        self.end_min = float(self.times[-1] if end_min is None else end_min)
        self.fill_limit_pct = 100 * result.parameters.max_charge_filling
        p = result.parameters
        volumes = math.pi * p.mill_diameter_m**2 / 4 * p.mill_length_m * np.array([2/5, 3/5])
        bulk_density = p.material_density_t_m3 * (1 - p.powder_void_fraction)
        self.material_limits_t = volumes * bulk_density * (p.max_charge_filling
            - (1 - p.ball_void_fraction) * np.array([p.ball_fill1, p.ball_fill2]))
        self.live = live
        self.control = control
        self.figure = Figure(figsize=(12, 8), dpi=100, facecolor="#f4f7fa")
        title = "Cement mill · PPO control" if control is not None else "Cement mill · process overview"
        self.figure.text(.05, .965, title,
                         fontsize=19, weight="bold", color=COLORS["text"])
        self.caption = self.figure.text(.05, .927, "", fontsize=10, color="#526778")
        self.scheme = self.figure.add_axes([.025, .605, .745, .29])
        self.scheme.set(xlim=(0, 12), ylim=(0, 4))
        self.scheme.axis("off")
        self.fills, self.mass_labels, self.charge_labels = [], [], []
        for x, title in ((2., "Chamber 1"), (5.1, "Chamber 2")):
            self.scheme.add_patch(Rectangle((x, 1.3), 1.7, 1.8,
                                            facecolor="#e7eef3", edgecolor="none"))
            fill = Rectangle((x + .06, 1.36), 1.58, 0,
                             facecolor="#77bbc5", edgecolor="none")
            self.scheme.add_patch(fill)
            self.scheme.add_patch(Rectangle((x, 1.3), 1.7, 1.8,
                                            fill=False, edgecolor="#40576a", lw=1.6))
            limit_y = 1.36 + 1.68
            self.scheme.plot([x + .06, x + 1.64], [limit_y, limit_y],
                             color='#b52828', lw=1, ls='--')
            self.scheme.text(x + .85, 3.6, title, ha="center", weight="bold",
                             color=COLORS["text"], fontsize=11)
            self.charge_labels.append(self.scheme.text(x + .85, 3.22, "",
                                      ha="center", color="#526778", fontsize=9))
            self.fills.append(fill)
            for position in ([.5] if x == 2. else [1/3, 2/3]):
                self.scheme.plot([x+1.7*position]*2, [1.3, 3.1],
                                 color='#40576a', lw=.8, ls='--')
            self.mass_labels.append(self.scheme.text(x + .85, 2.15, "",
                                    ha="center", va="center", weight="bold", fontsize=11))
        self.scheme.text(4.4, 3.35, "Diaphragm", ha="center", fontsize=9, color="#526778")
        self.scheme.add_patch(Rectangle((4.27, 1.75), .15, .9,
                                        facecolor="#91a2b0", hatch="///"))
        self.scheme.add_patch(Rectangle((8.1, 1.5), 1.45, 1.5,
                                        facecolor="#e7eef3", edgecolor="#40576a", lw=1.6))
        self.scheme.text(8.825, 2.25, "Separator", ha="center", va="center",
                         weight="bold", color=COLORS["text"], fontsize=11)
        self.flow_labels, self.paths, self.dots = {}, {}, {}
        self._flow("feed_tph", "Feed", [(0.1, 2.2), (2., 2.2)], (.95, 2.8), COLORS["feed"])
        self._flow("transfer_tph", "Transfer", [(3.7, 2.2), (5.1, 2.2)], (4.4, 1.2), COLORS["transfer"])
        self._flow("discharge_tph", "Discharge", [(6.8, 2.2), (8.1, 2.2)], (7.45, 2.8), COLORS["discharge"])
        self._flow("product_tph", "Product", [(9.55, 2.2), (11.8, 2.2)], (10.75, 2.8), COLORS["product"])
        self._flow("recycle_tph", "Return", [(8.825, 1.5), (8.825, .6),
                   (2.85, .6), (2.85, 1.3)], (5.8, .05), COLORS["recycle"])
        self.level_note = self.figure.text(.05, .573,
                         "Bars show material inventory relative to the overfill limit (0–100%). "
                         "Charge includes grinding media and material.\n"
                         f"Red line: the inventory limit at {self.fill_limit_pct:.1f}% chamber filling.",
                         fontsize=8, color="#657786")
        self.metrics = self.figure.add_axes([.79, .62, .19, .28])
        self.metrics.axis("off")
        self.metrics.text(0, 1, "AT THE SELECTED TIME", weight="bold", fontsize=10,
                          color="#526778", va="top")
        self.metric_text = []
        for y, label in ((.78, "Product flow"), (.57, "Estimated Blaine from D32"),
                         (.36, "Power"), (.15, "Total production")):
            self.metrics.text(0, y + .045, label, fontsize=9, color="#657786")
            self.metric_text.append(self.metrics.text(0, y - .045, "",
                                    fontsize=16, weight="bold", color=COLORS["text"]))
        panels = [
            ("Flow rates", "t/h", [("feed_tph", "Feed", COLORS["feed"]),
              ("product_tph", "Product", COLORS["product"]), ("recycle_tph", "Return", COLORS["recycle"])]),
            ("Chamber inventories", "t", [("chamber1_t", "Chamber 1", "#168d98"),
              ("chamber2_t", "Chamber 2", "#556eac")]),
            ("Estimated Blaine from D32", "cm²/g", [("blaine_cm2_g", "Blaine", "#556eac")]),
            ("Power draw", "kW", [("power_kw", "Mill and separator", "#168d98")]),
        ]
        positions = ((.07, .345), (.57, .345), (.07, .075), (.57, .075))
        width = .39
        if control is not None:
            flows, mass, quality, power = panels
            if "requested_feed_change_tph" in self.s:
                flows = ("Feed and product", "t/h", flows[2][:2])
            panels = [flows, mass, power, quality,
                      ("Separator speed", "rpm", [("separator_rpm", "Speed", "#cc7930")]),
                      ("Speed change per step", "rpm", [
                          ("requested_rpm_change", "Requested", "#556eac"),
                          ("applied_rpm_change", "Applied", "#cc7930")])]
            positions = [(x, y) for y in (.345, .075) for x in (.06, .39, .72)]
            width = .235
        self.traces, self.cursors, self.plot_axes = [], [], []
        for panel, (x, y) in zip(panels, positions):
            title, unit, columns = panel
            ax = self.figure.add_axes([x, y, width, .17], facecolor="white")
            ax.set(title=title, xlabel="Time [min]", ylabel=unit,
                   xlim=(0, max(1., self.end_min)))
            self.plot_axes.append((ax, [key for key, _, _ in columns]))
            is_quality = control is not None and columns[0][0] == "blaine_cm2_g"
            if is_quality:
                ax.axhspan(control.target_blaine - control.tolerance, control.target_blaine + control.tolerance,
                           color="#dceee6", label="Tolerance band")
                ax.axhline(control.target_blaine, color="#637b70", linestyle="--", linewidth=1)
            ax.tick_params(labelsize=8)
            ax.title.set_fontsize(10)
            ax.xaxis.label.set_size(8)
            ax.yaxis.label.set_size(8)
            ax.grid(alpha=.15)
            for key, label, color in columns:
                rpm = key in ("separator_rpm", "requested_rpm_change", "applied_rpm_change")
                line, = ax.plot([], [], color=color, label=label, lw=1.8,
                                drawstyle="steps-pre" if rpm else "default",
                                linestyle="--" if key == "requested_rpm_change" else "-")
                self.traces.append((line, key))
            ax.legend(loc="upper right", fontsize=7, framealpha=.85)
            self.cursors.append(ax.axvline(0, color="#718493", lw=1, ls="--"))
        self._set_plot_limits()
        self.footer = self.figure.text(.05, .008, '', fontsize=8, color="#657786")
        self.footer.set_text("Step simulation" if live else "Simulation playback")
        self.index = -1
        self.update(0)

    def set_result(self, result):
        """Aktualizuje historię i skale wykresów dla nowego wyniku."""
        self.result = result
        self.s = {key: np.asarray(value) for key, value in result.series.items()}
        self.times = self.s['time_min']
        self._set_plot_limits()
        self.index = -1

    def _set_plot_limits(self):
        for ax, keys in self.plot_axes:
            finite = np.concatenate([self.s[key][np.isfinite(self.s[key])] for key in keys])
            if "requested_rpm_change" in keys:
                extent = self.control.rpm_step * 1.12
                ax.set_ylim(-extent, extent)
            elif self.control is not None and keys[0] in ("blaine_cm2_g", "separator_rpm"):
                if keys[0] == "blaine_cm2_g":
                    target = self.control.target_blaine
                    finite = np.r_[finite, target - self.control.tolerance, target + self.control.tolerance]
                low, high = float(finite.min()), float(finite.max())
                pad = max(20, (high - low) * .12)
                ax.set_ylim(low - pad, high + pad)
            else:
                high = max(1., float(finite.max()) * 1.12) if finite.size else 1.
                ax.set_ylim(0, high)

    def _flow(self, key, label, points, label_position, color):
        points = np.asarray(points, dtype=float)
        self.paths[key] = points
        for index, (start, end) in enumerate(zip(points[:-1], points[1:])):
            arrow = FancyArrowPatch(start, end, arrowstyle="-|>" if index == len(points) - 2 else "-",
                                    mutation_scale=13, color=color, lw=2)
            self.scheme.add_patch(arrow)
        self.flow_labels[key] = self.scheme.text(*label_position, "", ha="center",
                                                fontsize=9, color=color)
        dot, = self.scheme.plot([], [], "o", color=color, ms=5)
        self.dots[key] = dot
        self.flow_labels[key].flow_name = label

    def update(self, minute, phase=0):
        """Wyświetla próbkę wyniku najbliższą wybranemu czasowi."""
        minute = float(np.clip(minute, self.times[0], self.times[-1]))
        index = int(np.searchsorted(self.times, minute))
        index = min(index, len(self.times) - 1)
        if index and abs(self.times[index - 1] - minute) < abs(self.times[index] - minute):
            index -= 1
        if index != self.index:
            self.index = index
            at = lambda key: float(self.s[key][index])
            self.caption.set_text(f"Time: {self.times[index]:.1f} / {self.end_min:g} min   ·   "
                                  f"Feed: {at('feed_tph'):g} t/h   ·   "
                                  f"Separator: {at('separator_rpm'):g} rpm   ·   Resistance: {at('hardness'):g}"
                                  f"   ·   Gas flow: {at('gas_flow_nm3_h'):.0f} Nm³/h")
            for i, (fill, label) in enumerate(zip(self.fills, self.mass_labels), 1):
                filling = at(f'chamber{i}_fill_pct')
                mass = max(0., at(f'chamber{i}_t'))
                load = mass / self.material_limits_t[i - 1]
                fill.set_height(1.68 * np.clip(load, 0, 1))
                fill.set_facecolor('#d48383' if load >= 1 - 1e-10 else '#77bbc5')
                label.set_text(f"{mass:.2f} t\n{100 * load:.1f}% of limit")
                self.charge_labels[i - 1].set_text(f"Charge: {filling:.1f}% vol.")
            if self.s['terminated'][index]:
                chamber = int(self.s['jammed_chamber'][index])
                self.footer.set_text(f'Overfill in chamber {chamber}. Simulation ended at the filling limit.')
            else:
                self.footer.set_text('Step simulation' if self.live else 'Simulation playback')
            for key, label in self.flow_labels.items():
                label.set_text(f"{label.flow_name}\n{at(key):.1f} t/h")
            blaine = at("blaine_cm2_g")
            values = (f"{at('product_tph'):.2f} t/h",
                      f"{blaine:.0f} cm²/g" if math.isfinite(blaine) else "No product",
                      f"{at('power_kw'):.0f} kW", f"{at('product_total_t'):.2f} t")
            for label, value in zip(self.metric_text, values):
                label.set_text(value)
            for line, key in self.traces:
                line.set_data(self.times[:index + 1], self.s[key][:index + 1])
            for cursor in self.cursors:
                cursor.set_xdata([self.times[index], self.times[index]])
        for key, dot in self.dots.items():
            flow = max(0., float(self.s[key][index]))
            dot.set_visible(flow > 1e-8)
            points = self.paths[key]
            lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
            distance = (phase % 1) * lengths.sum()
            segment = min(int(np.searchsorted(np.cumsum(lengths), distance)), len(lengths) - 1)
            previous = lengths[:segment].sum()
            point = points[segment] + (points[segment + 1] - points[segment]) * ((distance - previous) / lengths[segment])
            dot.set_data([point[0]], [point[1]])


class LiveWindow:
    """Obsługuje sterowanie krokami symulacji i zmianę nastaw w oknie."""

    def __init__(self, inputs, minutes=120, *, agent=None):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        Scenario(before=inputs, after=inputs, duration_min=minutes, step_min=0)
        self.agent = agent
        self.simulation = MillSimulation() if agent is None else agent
        self.initial_inputs = inputs
        self.rows = [self.initial_row()]
        self.result = self.simulation.result(self.rows)
        self.end = minutes
        self.step_min = 1.
        self.playing = False
        self.timer = None
        self.phase = 0.
        self.root = tk.Tk()
        self.root.title('Cement mill — PPO control' if agent else 'Cement mill — step simulation')
        self.root.geometry('1200x950')
        self.root.minsize(960, 800)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.view = ProcessFigure(self.result, end_min=minutes, live=True,
                                  control=agent.config if agent else None)
        controls = ttk.Frame(self.root, padding=(12, 8))
        controls.pack(side=tk.BOTTOM, fill=tk.X)
        self.values = []
        self.apply_button = None
        self.agent_action = None
        if self.agent is None:
            self.manual_controls(controls, inputs)
        else:
            label = next((name for name, path in saved_models().items() if path == agent.path), agent.path.name)
            ttk.Label(controls, text=f"{label} · {SCENARIO_LABELS[agent.scenario]}",
                      wraplength=930).pack(anchor="w")
            ttk.Label(controls, text="PPO step: 1 min · simulated observations").pack(anchor="w")
            self.agent_action = tk.StringVar()
            ttk.Label(controls, textvariable=self.agent_action).pack(anchor="w", pady=(0, 5))
        buttons = ttk.Frame(controls)
        buttons.pack(fill=tk.X)
        self.step_button = ttk.Button(buttons, text='Step', command=self.step_once)
        self.step_button.pack(side=tk.LEFT)
        self.play_button = ttk.Button(buttons, text='Start', command=self.toggle)
        self.play_button.pack(side=tk.LEFT, padx=8)
        ttk.Button(buttons, text='Restart', command=self.reset).pack(side=tk.LEFT)
        self.clock = ttk.Label(buttons)
        self.clock.pack(side=tk.RIGHT)
        self.error = tk.StringVar()
        ttk.Label(controls, textvariable=self.error, foreground='#b52828').pack(anchor='w', pady=(4, 0))
        self.canvas = FigureCanvasTkAgg(self.view.figure, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.render()

    def manual_controls(self, controls, inputs):
        settings = ttk.Frame(controls)
        settings.pack(fill=tk.X)
        for column, (label, value) in enumerate((('Feed [t/h]', inputs.feed_tph),
                ('Separator [rpm]', inputs.separator_rpm), ('Resistance [0.5–2]', inputs.hardness),
                ('Step [min]', self.step_min), ('Mill outlet gas flow [Nm³/h]', inputs.gas_flow_nm3_h))):
            ttk.Label(settings, text=label).grid(row=0, column=column, sticky='w', padx=(0, 12))
            variable = tk.StringVar(value=f'{value:g}')
            ttk.Entry(settings, textvariable=variable, width=16).grid(
                row=1, column=column, sticky='ew', padx=(0, 12))
            self.values.append(variable)
        self.apply_button = ttk.Button(settings, text='Apply settings', command=self.apply_settings)
        self.apply_button.grid(row=1, column=5, padx=(0, 12))
        ttk.Label(controls, text='Select Apply settings or Step to use the new values. '
                  'The run is saved when you close the window.').pack(anchor='w', pady=(5, 6))

    def initial_row(self):
        return self.agent.reset() if self.agent else self.simulation.reset(self.initial_inputs)

    @property
    def minute(self):
        return self.rows[-1]["time_min"]

    @property
    def finished(self):
        if self.agent:
            return self.agent.finished
        return self.minute >= self.end or self.simulation.terminated

    def apply_settings(self):
        if self.finished:
            return False
        if self.agent is not None:
            return True
        try:
            feed, rpm, hardness, duration, gas = (float(value.get().strip().replace(',', '.'))
                                             for value in self.values)
            inputs = Inputs(feed, rpm, hardness, gas)
            if not math.isfinite(duration) or not 0.01 <= duration <= 60:
                raise ValueError('Step length must be between 0.01 and 60 minutes.')
        except ValueError as error:
            self.pause()
            self.error.set(str(error).replace('feed_tph', 'Feed').replace(
                'separator_rpm', 'Separator speed').replace('hardness', 'Grinding resistance').replace(
                'gas_flow_nm3_h', 'Mill outlet gas flow'))
            return False
        self.rows[-1] = self.simulation.set_inputs(inputs)
        self.step_min = duration
        self.error.set('')
        self.render()
        return True

    def step_once(self):
        self.pause()
        if not self.finished and self.apply_settings():
            self.advance()

    def advance(self):
        if self.finished:
            self.pause()
            return
        try:
            if self.agent:
                self.rows.append(self.agent.step())
            else:
                self.rows.append(self.simulation.step(min(self.step_min, self.end - self.minute)))
        except (ValueError, RuntimeError) as error:
            self.pause()
            self.error.set(str(error))
            return
        self.phase += .2
        if self.finished:
            self.pause()
        if self.rows[-1]["terminated"]:
            chamber = self.rows[-1]['jammed_chamber']
            self.error.set(f'Overfill in chamber {chamber}. Select Restart to continue.')
        self.render()

    def toggle(self):
        if self.playing:
            self.pause()
        elif not self.finished and self.apply_settings():
            self.playing = True
            self.play_button.configure(text='Pause')
            self.timer = self.root.after(200, self.tick)

    def tick(self):
        self.timer = None
        if self.playing:
            self.advance()
            if self.playing:
                self.timer = self.root.after(200, self.tick)

    def pause(self):
        self.playing = False
        self.play_button.configure(text='Start')
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def reset(self):
        self.pause()
        self.rows = [self.initial_row()]
        for variable, value in zip(self.values, (self.initial_inputs.feed_tph,
                self.initial_inputs.separator_rpm, self.initial_inputs.hardness, 1,
                self.initial_inputs.gas_flow_nm3_h)):
            variable.set(f'{value:g}')
        self.step_min = 1.
        self.phase = 0.
        self.error.set('')
        self.render()

    def render(self):
        self.result = self.simulation.result(self.rows)
        self.view.set_result(self.result)
        self.view.update(self.minute, self.phase)
        self.clock.configure(text=f'{self.minute:.2f} / {self.end:g} min')
        if self.agent_action is not None:
            row = self.rows[-1]
            text = (f"Separator: requested {row['requested_rpm_change']:+.1f} rpm"
                    f" · applied {row['applied_rpm_change']:+.1f} rpm")
            if self.agent.controls_feed:
                text += (f"\nFeed: requested {row['requested_feed_change_tph']:+.1f} t/h"
                         f" · applied {row['applied_feed_change_tph']:+.1f} t/h")
            self.agent_action.set(text)
        state = 'disabled' if self.finished else 'normal'
        for button in (self.step_button, self.play_button, self.apply_button):
            if button is not None:
                button.configure(state=state)
        self.canvas.draw_idle()

    def close(self):
        self.pause()
        for callback in self.root.tk.call('after', 'info'):
            self.root.tk.call('after', 'cancel', callback)
        self.root.destroy()


def show_live(inputs, minutes=120, *, agent=None):
    window = LiveWindow(inputs, minutes=minutes, agent=agent)
    window.root.mainloop()
    return window.result


class PlaybackWindow:
    def __init__(self, result):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.root = tk.Tk()
        self.root.title("Cement mill simulator")
        self.root.geometry("1200x900")
        self.root.minsize(960, 760)
        self.view = ProcessFigure(result)
        self.end = float(self.view.times[-1])
        self.minute = 0.
        self.playing = False
        self.timer = None
        self.last_tick = time.perf_counter()
        self.phase = 0.
        self._setting_slider = False
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        controls = ttk.Frame(self.root, padding=(12, 8))
        controls.pack(side=tk.BOTTOM, fill=tk.X)
        self.play_button = ttk.Button(controls, text="▶ Play", command=self.toggle)
        self.play_button.pack(side=tk.LEFT)
        ttk.Button(controls, text="↺ Restart", command=self.reset).pack(side=tk.LEFT, padx=8)
        ttk.Label(controls, text="Speed:").pack(side=tk.LEFT)
        self.speed = tk.StringVar(value="120")
        ttk.Combobox(controls, textvariable=self.speed, width=5, state="readonly",
                     values=("1", "10", "30", "60", "120", "600")).pack(side=tk.LEFT, padx=4)
        ttk.Label(controls, text="×").pack(side=tk.LEFT)
        self.clock = ttk.Label(controls, text=f"0.0 / {self.end:g} min", width=20)
        self.clock.pack(side=tk.RIGHT)
        self.slider = ttk.Scale(controls, from_=0, to=self.end, command=self.seek)
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=15)
        self.canvas = FigureCanvasTkAgg(self.view.figure, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.root.bind("<space>", lambda event: self.toggle())
        self.canvas.draw()

    def toggle(self):
        if self.playing:
            self.pause()
            return
        if self.minute >= self.end:
            self.minute = 0.
        self.playing = True
        self.play_button.configure(text="⏸ Pause")
        self.last_tick = time.perf_counter()
        self.tick()

    def pause(self):
        self.playing = False
        self.play_button.configure(text="▶ Play")
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def reset(self):
        self.pause()
        self.minute, self.phase = 0., 0.
        self.render()

    def seek(self, value):
        if self._setting_slider:
            return
        self.pause()
        self.minute = float(value)
        self.render()

    def render(self):
        self.view.update(self.minute, self.phase)
        self.clock.configure(text=f"{self.view.times[self.view.index]:.1f} / {self.end:g} min")
        self._setting_slider = True
        try:
            self.slider.set(self.minute)
        finally:
            self._setting_slider = False
        self.canvas.draw_idle()

    def tick(self):
        self.timer = None
        if not self.playing:
            return
        now = time.perf_counter()
        elapsed = now - self.last_tick
        self.last_tick = now
        self.minute = min(self.end, self.minute + elapsed * float(self.speed.get()) / 60)
        self.phase += elapsed * .6
        self.render()
        if self.minute >= self.end:
            self.pause()
        else:
            self.timer = self.root.after(80, self.tick)

    def close(self):
        self.pause()
        self.root.destroy()


def show(result):
    window = PlaybackWindow(result)
    window.root.mainloop()
