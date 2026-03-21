import os
import json
import numpy as np

from ArcAgent import ArcAgent
from ArcProblem import ArcProblem
from ArcSet import ArcSet
from ArcData import ArcData


TRAINING_FOLDER = "training_c"


def load_arc_problem_from_json(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)

    train_sets = []
    for pair in data["train"]:
        train_sets.append(
            ArcSet(
                ArcData(np.array(pair["input"])),
                ArcData(np.array(pair["output"]))
            )
        )

    # Assuming only one test pair
    test_pair = data["test"][0]

    test_set = ArcSet(
        ArcData(np.array(test_pair["input"])),
        ArcData(np.array(test_pair["output"]))
    )

    problem_name = os.path.basename(filepath)

    return ArcProblem(problem_name, train_sets, test_set)


def run_problem(agent, problem):
    predictions = agent.make_predictions(problem)
    true_output = problem.test_set().get_output_data().data()

    for pred in predictions:
        if np.array_equal(pred, true_output):
            return True

    return False


def main():
    agent = ArcAgent()

    files = sorted([
        f for f in os.listdir(TRAINING_FOLDER)
        if f.endswith(".json")
    ])

    total = len(files)
    correct = 0

    for filename in files:
        path = os.path.join(TRAINING_FOLDER, filename)
        problem = load_arc_problem_from_json(path)

        print(f"Testing {filename}...")

        predictions = agent.make_predictions(problem)
        true_output = problem.test_set().get_output_data().data()

        matched = False
        for pred in predictions:
            if np.array_equal(pred, true_output):
                matched = True
                break

        if matched:
            print("  Correct")
            correct += 1
        else:
            print("  Incorrect")
            print("  Predictions were:")
            for p in predictions:
                print(p)
            print("  Expected:")
            print(true_output)

    print("\n=====================")
    print(f"FINAL SCORE: {correct} / {total}")
    print("=====================")


if __name__ == "__main__":
    main()