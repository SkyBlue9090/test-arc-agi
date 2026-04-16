import os
import json
import time
import numpy as np

from ArcAgent import ArcAgent
from ArcProblem import ArcProblem
from ArcSet import ArcSet
from ArcData import ArcData

ROOT_FOLDER = "Milestones"   # Now this contains subfolders


def load_arc_problem(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)

    train_sets = [
        ArcSet(
            ArcData(np.array(pair["input"])),
            ArcData(np.array(pair["output"]))
        )
        for pair in data["train"]
    ]

    test_pair = data["test"][0]
    test_set = ArcSet(
        ArcData(np.array(test_pair["input"])),
        ArcData(np.array(test_pair["output"]))
    )

    problem_name = os.path.basename(filepath)
    return ArcProblem(problem_name, train_sets, test_set)


def test_agent_on_problem(agent, problem):
    predictions = agent.make_predictions(problem)
    true_output = problem.test_set().get_output_data().data()

    for pred in predictions:
        if np.array_equal(pred, true_output):
            return True, predictions, true_output

    return False, predictions, true_output


def run_folder(agent, folder_path):
    files = sorted([
        f for f in os.listdir(folder_path) if f.endswith(".json")
    ])

    total = len(files)
    correct = 0
    total_time = 0.0

    print(f"\n===== FOLDER: {folder_path} =====")

    for filename in files:
        path = os.path.join(folder_path, filename)
        problem = load_arc_problem(path)

        print(f"Testing {filename}...")

        start = time.perf_counter()
        matched, predictions, true_output = test_agent_on_problem(agent, problem)
        elapsed = time.perf_counter() - start

        total_time += elapsed

        if matched:
            print(f"  Correct  ({elapsed:.3f}s)")
            correct += 1
        else:
            print(f"  Incorrect  ({elapsed:.3f}s)")

    avg_time = total_time / total if total > 0 else 0.0

    print(f"\n--- Folder Summary ---")
    print(f"Score:        {correct} / {total}")
    print(f"Total Time:   {total_time:.3f}s")
    print(f"Avg Time:     {avg_time:.3f}s")

    return correct, total, total_time


def main():
    agent = ArcAgent()

    subfolders = [
        os.path.join(ROOT_FOLDER, d)
        for d in os.listdir(ROOT_FOLDER)
        if os.path.isdir(os.path.join(ROOT_FOLDER, d))
    ]

    global_correct = 0
    global_total = 0
    global_time = 0.0

    for folder in sorted(subfolders):
        correct, total, total_time = run_folder(agent, folder)

        global_correct += correct
        global_total += total
        global_time += total_time

    global_avg = global_time / global_total if global_total > 0 else 0.0

    print("\n=====================")
    print("OVERALL RESULTS")
    print("=====================")
    print(f"FINAL SCORE:    {global_correct} / {global_total}")
    print(f"TOTAL TIME:     {global_time:.3f}s")
    print(f"AVERAGE TIME:   {global_avg:.3f}s per problem")
    print("=====================")


if __name__ == "__main__":
    main()