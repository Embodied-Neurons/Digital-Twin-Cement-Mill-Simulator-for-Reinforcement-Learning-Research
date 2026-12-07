"""Wspolne porownanie nastaw stalych, sterownika odniesienia i agenta PPO."""

import csv
import math
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import Inputs, MillSimulation
from experiment_runner import run_reference_experiment
from scenarios import ControllerConfig, ExperimentConfig

COMMON_COLUMNS = [
	"strategy",
	"time_min",
	"blaine_cm2_g",
	"separator_rpm",
	"feed_tph",
	"jam_event",
	"data_origin",
]

def run_constant_experiment(inputs, duration_min, cement_id=6, start_empty=True):
	"""Symulacja przy niezmiennych nastawach."""
	simulation = MillSimulation(cement_id=cement_id)
	observation = simulation.reset(inputs, start_empty=start_empty)
	rows = [observation]
	
	while simulation.time_min < duration_min:
		remaining = duration_min - simulation.time_min
		step_min = min(1.0, remaining)
		observation = simulation.step(step_min)
		rows.append(observation)
	
	return simulation.result(rows)

def rows_from_result(result, strategy, data_origin):
	"""Konwertuje Result z model.py do wspolnego formatu porownania."""
	rows = []
	series = result.series
	count = len(series["time_min"])
	
	for index in range(count):
		row = {
			"strategy": strategy,
			"time_min": float(series["time_min"][index]),
			"blaine_cm2_g": float(series["blaine_cm2_g"][index]),
			"separator_rpm": float(series["separator_rpm"][index]),
			"feed_tph": float(series["feed_tph"][index]),
			"jam_event": None,
			"data_origin": data_origin}
		rows.append(row)
	
	return rows

def load_agent_csv(path):
	"""Wczytuje przebieg agenta zapisany we wspolnym formacie CSV
	time_min, blaine_cm2_g, separator_rpm, opcjonalne: feed_tph, jam_event
	"""
	rows = []
	with open(path, "r", newline="", encoding="utf-8-sig") as file:
		reader = csv.DictReader(file)
		required = ("time_min", "blaine_cm2_g", "separator_rpm")
		if reader.fieldnames is None:
			raise ValueError("CSV agenta jest pusty albo nie ma naglowka.")
		for column in required:
			if column not in reader.fieldnames:
				raise ValueError("Brak wymaganej kolumny w CSV agenta:" + column)
		
		for source_row in reader:
			time_value = float(source_row["time_min"])
			blaine_value = float(source_row["blaine_cm2_g"])
			rpm_value = float(source_row["separator_rpm"])
			feed_value = None
			jam_event = None
			
			if source_row.get("feed_tph", "").strip() != "":
				feed_value = float(source_row["feed_tph"])
			if source_row.get("jam_event", "").strip() != "":
				raw_event = source_row["jam_event"].strip().lower()
				jam_event = raw_event in ("1", "true", "yes", "tak")
			
			rows.append({
				"strategy": "PPO agent",
				"time_min": time_value,
				"blaine_cm2_g": blaine_value,
				"separator_rpm": rpm_value,
				"feed_tph": feed_value,
				"jam_event": jam_event,
				"data_origin": "agent_csv",
			})
	
	if len(rows) < 2:
		raise ValueError("CSV agenta musi zawierac co najmniej dwa pomiary.")
	rows.sort(key=lambda row: row["time_min"])
	return rows

def make_demo_agent_rows(duration_min, target_blaine, initial_rpm, feed_tph):
	"""Tworzy jawnie syntetyczny przebieg do sprawdzenia wykresow i metryk"""
	rows = []
	time_value = 0.0
	
	while time_value <= duration_min:
		if time_value == 0:
			blaine_value = math.nan
		else:
			settling = 115.0 * math.exp(-time_value / 35.0)
			oscillation = 28.0 * math.sin(time_value / 13.0)
			blaine_value = target_blaine - settling + oscillation
		
		rpm_value = initial_rpm + 75.0 * (1.0 - math.exp(-time_value / 45.0))
		rpm_value += 8.0 * math.sin(time_value / 18.0)
		
		rows.append({
			"strategy": "PPO agent (demo)",
			"time_min": time_value,
			"blaine_cm2_g": blaine_value,
			"separator_rpm": rpm_value,
			"feed_tph": feed_tph,
			"jam_event": None,
			"data_origin": "synthetic_demo_not_trained_agent",
		})
		time_value += 1.0
	
	if rows[-1]["time_min"] < duration_min:
		time_value = duration_min
		rows.append({
			"strategy": "PPO agent (demo)",
			"time_min": time_value,
			"blaine_cm2_g": target_blaine,
			"separator_rpm": rows[-1]["separator_rpm"],
			"feed_tph": feed_tph,
			"jam_event": None,
			"data_origin": "synthetic_demo_not_trained_agent"})
	return rows

def calculate_metrics(rows, target_blaine, tolerance):
	"""Liczy metryki wazone czasem pomiedzy kolejnymi pomiarami"""
	ordered = sorted(rows, key=lambda row: row["time_min"])
	absolute_error_sum = 0.0
	squared_error_sum = 0.0
	signed_error_sum = 0.0
	valid_time = 0.0
	time_in_tolerance = 0.0
	jam_events_available = False
	jam_count = 0
	
	for row in ordered:
		if row.get("jam_event") is not None:
			jam_events_available = True
			if row["jam_event"]:
				jam_count += 1
	
	index = 0
	while index < len(ordered) - 1:
		current = ordered[index]
		following = ordered[index + 1]
		duration = following["time_min"] - current["time_min"]
		blaine_value = current["blaine_cm2_g"]
		
		if duration < 0:
			raise ValueError("Czas w danych musi byc rosnacy.")
		
		if duration > 0 and math.isfinite(blaine_value):
			error = blaine_value - target_blaine
			absolute_error_sum += abs(error) * duration
			squared_error_sum += error * error * duration
			signed_error_sum += error * duration
			valid_time += duration
			
			if abs(error) <= tolerance:
				time_in_tolerance += duration
		
		index += 1
	
	if valid_time > 0:
		mae = absolute_error_sum / valid_time
		rmse = math.sqrt(squared_error_sum / valid_time)
		mean_error = signed_error_sum / valid_time
		tolerance_pct = 100.0 * time_in_tolerance / valid_time
	else:
		mae = None
		rmse = None
		mean_error = None
		tolerance_pct = None
	
	return {
		"target_blaine_cm2_g": target_blaine,
		"tolerance_cm2_g": tolerance,
		"mae_cm2_g": mae,
		"rmse_cm2_g": rmse,
		"mean_error_cm2_g": mean_error,
		"time_in_tolerance_min": time_in_tolerance,
		"valid_measurement_time_min": valid_time,
		"time_in_tolerance_pct": tolerance_pct,
		"jam_count": jam_count if jam_events_available else None,
		"jam_count_available": jam_events_available}

def write_timeseries_csv(all_rows, path):
	with open(path, "w", newline="", encoding="utf-8-sig") as file:
		writer = csv.DictWriter(file, fieldnames=COMMON_COLUMNS)
		writer.writeheader()
		for row in all_rows:
			writer.writerow(row)

def write_metrics_csv(metrics_rows, path):
	columns = [
		"strategy", "target_blaine_cm2_g", "tolerance_cm2_g",
		"mae_cm2_g", "rmse_cm2_g", "mean_error_cm2_g",
		"time_in_tolerance_min", "valid_measurement_time_min",
		"time_in_tolerance_pct", "jam_count", "jam_count_available"]
	
	with open(path, "w", newline="", encoding="utf-8-sig") as file:
		writer = csv.DictWriter(file, fieldnames=columns)
		writer.writeheader()
		writer.writerows(metrics_rows)

def save_comparison_plot(all_rows, target_blaine, tolerance, path):
	strategies = []
	for row in all_rows:
		if row["strategy"] not in strategies:
			strategies.append(row["strategy"])
	
	figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
	
	for strategy in strategies:
		strategy_rows = []
		for row in all_rows:
			if row["strategy"] == strategy:
				strategy_rows.append(row)
		strategy_rows.sort(key=lambda row: row["time_min"])
		
		times = [row["time_min"] for row in strategy_rows]
		blaine_values = [row["blaine_cm2_g"] for row in strategy_rows]
		rpm_values = [row["separator_rpm"] for row in strategy_rows]
		
		axes[0].plot(times, blaine_values, label=strategy)
		axes[1].step(times, rpm_values, where="post", label=strategy)
	
	axes[0].axhline(target_blaine, linestyle="--", label="Cel Blaine")
	axes[0].axhspan(target_blaine - tolerance, target_blaine + tolerance, alpha=0.15, label="Tolerancja")
	axes[0].set_ylabel("Blaine [cm2/g]")
	axes[0].set_title("Porownanie Blaina")
	axes[0].grid(True, alpha=0.25)
	axes[0].legend()
	axes[1].set_xlabel("Czas [min]")
	axes[1].set_ylabel("Obroty separatora [RPM]")
	axes[1].set_title("Porownanie obrotow separatora")
	axes[1].grid(True, alpha=0.25)
	axes[1].legend()
	figure.tight_layout()
	figure.savefig(path, dpi=160)
	plt.close(figure)

def run_comparison(
	duration_min=240.0,
	feed_tph=50.0,
	initial_rpm=669.9,
	hardness=1.0,
	cement_id=6,
	target_blaine=3500.0,
	tolerance=50.0,
	rpm_step=10.0,
	agent_csv=None,
	output_dir="results/comparison",
):
	inputs = Inputs(feed_tph, initial_rpm, hardness)
	controller_config = ControllerConfig(
		target_blaine=target_blaine,
		tolerance=tolerance,
		rpm_step=rpm_step)
	
	experiment_config = ExperimentConfig(
		inputs=inputs,
		duration_min=duration_min,
		start_empty=True,
		cement_id=cement_id,
		controller=controller_config)
	
	constant_result = run_constant_experiment(inputs, duration_min, cement_id=cement_id, start_empty=True)
	reference_result = run_reference_experiment(experiment_config)
	constant_rows = rows_from_result(constant_result, "Constant settings", "mill_simulation")
	reference_rows = rows_from_result(reference_result, "Reference controller", "mill_simulation")
	
	if agent_csv:
		agent_rows = load_agent_csv(agent_csv)
	else:
		agent_rows = make_demo_agent_rows(duration_min, target_blaine, initial_rpm, feed_tph)
	
	all_rows = constant_rows + reference_rows + agent_rows
	strategies = []
	for row in all_rows:
		if row["strategy"] not in strategies:
			strategies.append(row["strategy"])
	
	metrics_rows = []
	for strategy in strategies:
		strategy_rows = []
		for row in all_rows:
			if row["strategy"] == strategy:
				strategy_rows.append(row)
		metrics = calculate_metrics(strategy_rows, target_blaine, tolerance)
		metrics["strategy"] = strategy
		metrics_rows.append(metrics)
	
	output_path = Path(output_dir)
	output_path.mkdir(parents=True, exist_ok=True)
	
	timeseries_path = output_path / "comparison_timeseries.csv"
	metrics_path = output_path / "comparison_metrics.csv"
	plot_path = output_path / "comparison_blaine_rpm.png"
	write_timeseries_csv(all_rows, timeseries_path)
	write_metrics_csv(metrics_rows, metrics_path)
	save_comparison_plot(all_rows, target_blaine, tolerance, plot_path)
	
	return {
		"timeseries_csv": timeseries_path,
		"metrics_csv": metrics_path,
		"plot": plot_path,
		"metrics": metrics_rows,
		"agent_is_demo": agent_csv is None}
