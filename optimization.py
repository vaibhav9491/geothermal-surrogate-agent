import os
import argparse
import pandas as pd
import torch
import joblib
import numpy as np
import matplotlib.pyplot as plt
import random

from predict_surrogate import UNet, load_model_bundle, find_model_for_shape, predict_and_plot


# -----------------------------
# Genetic Algorithm Section
# -----------------------------
def genetic_selection(results, generations=5, mutation_rate=0.2):
    """
    Apply a simple Genetic Algorithm (GA) to evolve toward the best geothermal site.
    Each CSV file = one candidate solution.
    The goal is to maximize average temperature.
    """
    population = results.copy()  # initial population (list of dicts)
    print("\n🧬 Starting Genetic Optimization...")

    for gen in range(generations):
        # Sort population by fitness (avg temperature)
        population.sort(key=lambda x: x["average_temperature"], reverse=True)
        best = population[0]["average_temperature"]

        print(f"  Generation {gen+1} | Best Avg Temp: {best:.2f} °C")

        # Selection: take top half
        survivors = population[:len(population)//2]

        # Crossover: average properties from two parents
        children = []
        while len(children) < len(population) - len(survivors):
            parents = random.sample(survivors, 2)
            child_temp = (parents[0]["average_temperature"] + parents[1]["average_temperature"]) / 2
            children.append({
                "file": f"offspring_{len(children)+1}",
                "average_temperature": child_temp,
                "output_folder": "virtual"
            })

        # Mutation: randomly perturb some offspring
        for child in children:
            if random.random() < mutation_rate:
                mutation = np.random.uniform(-0.05, 0.05) * child["average_temperature"]
                child["average_temperature"] += mutation

        population = survivors + children

    # Return the evolved best candidate
    population.sort(key=lambda x: x["average_temperature"], reverse=True)
    best_candidate = population[0]
    print(f"\n🏆 Genetic Optimization Result → {best_candidate['file']} ({best_candidate['average_temperature']:.2f} °C)")
    return best_candidate


# -----------------------------
# Evaluation & Prediction
# -----------------------------
def evaluate_files(input_folder, models_root, output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("🖥️ Using device:", device)

    results = []
    all_csv_files = [f for f in os.listdir(input_folder) if f.endswith(".csv")]

    if not all_csv_files:
        raise ValueError("No CSV files found in the input folder.")

    for file_name in all_csv_files:
        file_path = os.path.join(input_folder, file_name)
        df = pd.read_csv(file_path)
        model_dir = find_model_for_shape(models_root, len(df))
        model, sx, sy, grid_shape = load_model_bundle(model_dir, device)

        # Predict & get output dir
        input_name = os.path.splitext(file_name)[0]
        output_subfolder = os.path.join(output_dir, input_name)
        os.makedirs(output_subfolder, exist_ok=True)

        # Run prediction
        predict_and_plot(df, model, sx, sy, grid_shape, device, output_subfolder)

        # Analyze predicted output
        predicted_csv = os.path.join(output_subfolder, "predicted_temperature.csv")
        df_pred = pd.read_csv(predicted_csv)
        avg_temp = df_pred["Predicted_Temperature_C"].mean()

        results.append({
            "file": file_name,
            "average_temperature": avg_temp,
            "output_folder": output_subfolder
        })

    # Rank results
    results.sort(key=lambda x: x["average_temperature"], reverse=True)

    # Print summary table
    print("\n📊 Summary (Highest Avg Temp First):")
    for rank, result in enumerate(results, 1):
        print(f"{rank}. {result['file']} → Avg Temp: {result['average_temperature']:.2f} °C → {result['output_folder']}")

    # Suggest best site
    best_site = results[0]
    print(f"\n✅ Initial Best Geothermal Candidate: {best_site['file']} with Avg Temp: {best_site['average_temperature']:.2f} °C")

    # Run Genetic Algorithm refinement
    best_ga = genetic_selection(results, generations=5, mutation_rate=0.15)

    # Optional: Save summary
    summary_path = os.path.join(output_dir, "summary_results.csv")
    pd.DataFrame(results).to_csv(summary_path, index=False)
    print(f"\n📁 Summary CSV saved to: {summary_path}")

    print(f"\n🌍 Final Optimized Recommendation: {best_ga['file']} → {best_ga['average_temperature']:.2f} °C")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-folder", required=True, help="Folder containing multiple CSVs")
    parser.add_argument("--models-root", required=True, help="Folder with trained models")
    parser.add_argument("--output-dir", required=True, help="Where to save predictions")
    args = parser.parse_args()

    evaluate_files(args.input_folder, args.models_root, args.output_dir)


if __name__ == "__main__":
    main()