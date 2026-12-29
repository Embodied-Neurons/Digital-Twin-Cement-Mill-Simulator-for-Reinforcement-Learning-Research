import argparse
from .comparison import run_comparison

def main():
	parser = argparse.ArgumentParser(description="Porownanie nastaw stalych, sterownika i agenta PPO")
	parser.add_argument("--minutes", type=float, default=240.0)
	parser.add_argument("--feed", type=float, default=50.0)
	parser.add_argument("--rpm", type=float, default=669.9)
	parser.add_argument("--hardness", type=float, default=1.0)
	parser.add_argument("--cement", type=int, default=6)
	parser.add_argument("--target", type=float, default=3500.0)
	parser.add_argument("--tolerance", type=float, default=50.0)
	parser.add_argument("--rpm-step", type=float, default=10.0)
	parser.add_argument("--agent-csv", help="CSV z przebiegiem PPO; bez niego zostana uzyte dane demonstracyjne.")
	parser.add_argument("--output", default="results/comparison", help="Folder na CSV i wykres.")
	args = parser.parse_args()
	
	try:
		result = run_comparison(
			duration_min=args.minutes,
			feed_tph=args.feed,
			initial_rpm=args.rpm,
			hardness=args.hardness,
			cement_id=args.cement,
			target_blaine=args.target,
			tolerance=args.tolerance,
			rpm_step=args.rpm_step,
			agent_csv=args.agent_csv,
			output_dir=args.output)
	
	except (ValueError, RuntimeError, OSError) as error:
		parser.error(str(error))
	
	print("Porownanie zakonczone.")
	if result["agent_is_demo"]:
		print("UWAGA: przebieg agenta PPO jest syntetyczny i sluzy tylko do testu.")
	print("\nMetryki:")
	for row in result["metrics"]:
		print("\n" + row["strategy"])
		print("  MAE:", row["mae_cm2_g"])
		print("  RMSE:", row["rmse_cm2_g"])
		print("  Czas w tolerancji [min]:", row["time_in_tolerance_min"])
		print("  Czas w tolerancji [%]:", row["time_in_tolerance_pct"])
		if row["jam_count_available"]:
			print("  Liczba zamielen:", row["jam_count"])
		else:
			print("  Liczba zamielen: brak danych")
	
	print("\nZapisane pliki:")
	print(result["timeseries_csv"])
	print(result["metrics_csv"])
	print(result["plot"])

if __name__ == "__main__":
	main()
