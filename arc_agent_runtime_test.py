import json
import time
import os
import numpy as np

from ArcAgent import ArcAgent
from ArcProblem import ArcProblem
from ArcSet import ArcSet
from ArcData import ArcData


# -------------------------
# CONFIGURE THIS PATH
# -------------------------
TRAINING_FOLDER = "training"  # change to your actual folder


def load_problem_from_json(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)

    train_sets = []
    for pair in data["train"]:
        inp = ArcData(np.array(pair["input"]))
        out = ArcData(np.array(pair["output"]))
        train_sets.append(ArcSet(inp, out))

    # Test set
    test_pair = data["test"][0]
    test_input = ArcData(np.array(test_pair["input"]))
    test_output = ArcData(np.array(test_pair["output"]))
    test_set = ArcSet(test_input, test_output)

    problem_id = os.path.basename(filepath).replace(".json", "")
    return ArcProblem(problem_id, train_sets, test_set)


def main():
    agent = ArcAgent()

    files = [f for f in os.listdir(TRAINING_FOLDER) if f.endswith(".json")]

    total_time = 0

    for file in files:
        problem = load_problem_from_json(os.path.join(TRAINING_FOLDER, file))

        start = time.time()
        agent.make_predictions(problem)
        end = time.time()

        runtime = end - start
        total_time += runtime

        print(f"{file} runtime: {runtime:.4f} seconds")

    print("\n--------------------------------")
    print(f"Total runtime: {total_time:.4f} seconds")
    print(f"Average per problem: {total_time / len(files):.4f} seconds")


if __name__ == "__main__":
    main()