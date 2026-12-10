import math
import random


JOBS = [
    ("Job 1", 12.0),
    ("Job 2", 7.0),
    ("Job 3", 19.0),
    ("Job 4", 5.0),
    ("Job 5", 14.0),
    ("Job 6", 9.0),
    ("Job 7", 16.0),
    ("Job 8", 11.0),
]

NUM_JOBS = len(JOBS)
NUM_MACHINES = 2

LOWER_BOUND = 0.0
UPPER_BOUND = 10.0


def decode_schedule(position: list[float]) -> tuple[list[list[int]], float]:
    order = sorted(range(NUM_JOBS), key=lambda j: position[j], reverse=True)
    loads = [0.0] * NUM_MACHINES
    machines: list[list[int]] = [[] for _ in range(NUM_MACHINES)]
    for job in order:
        machine = min(range(NUM_MACHINES), key=lambda m: loads[m])
        machines[machine].append(job)
        loads[machine] += JOBS[job][1]
    makespan = max(loads)
    return machines, makespan


def scheduling_objective(position: list[float]) -> float:
    _, makespan = decode_schedule(position)
    return makespan


NUM_WOLVES = 30
MAX_ITERATIONS = 100
DIMENSIONS = NUM_JOBS
RANDOM_SEED = 42


def initialize_pack(num_wolves: int, dim: int) -> list[list[float]]:
    return [
        [random.uniform(LOWER_BOUND, UPPER_BOUND) for _ in range(dim)]
        for _ in range(num_wolves)
    ]


def run_gwo_scheduling():
    print("Name: Ayush Saha")
    print("USN: 1BF24CS070")
    print("=" * 65)
    print("Starting Job Scheduling using Grey Wolf Optimizer...\n")

    random.seed(RANDOM_SEED)

    positions = initialize_pack(NUM_WOLVES, DIMENSIONS)

    alpha_pos = [0.0] * DIMENSIONS
    alpha_score = float("inf")

    beta_pos = [0.0] * DIMENSIONS
    beta_score = float("inf")

    delta_pos = [0.0] * DIMENSIONS
    delta_score = float("inf")

    for iteration in range(1, MAX_ITERATIONS + 1):
        for i in range(NUM_WOLVES):
            fitness = scheduling_objective(positions[i])

            if fitness < alpha_score:
                delta_score = beta_score
                delta_pos = beta_pos[:]

                beta_score = alpha_score
                beta_pos = alpha_pos[:]

                alpha_score = fitness
                alpha_pos = positions[i][:]
            elif fitness < beta_score:
                delta_score = beta_score
                delta_pos = beta_pos[:]

                beta_score = fitness
                beta_pos = positions[i][:]
            elif fitness < delta_score:
                delta_score = fitness
                delta_pos = positions[i][:]

        a = 2.0 - 2.0 * (iteration / MAX_ITERATIONS)

        for i in range(NUM_WOLVES):
            for d in range(DIMENSIONS):
                r1 = random.random()
                r2 = random.random()
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = abs(C1 * alpha_pos[d] - positions[i][d])
                X1 = alpha_pos[d] - A1 * D_alpha

                r1 = random.random()
                r2 = random.random()
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = abs(C2 * beta_pos[d] - positions[i][d])
                X2 = beta_pos[d] - A2 * D_beta

                r1 = random.random()
                r2 = random.random()
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = abs(C3 * delta_pos[d] - positions[i][d])
                X3 = delta_pos[d] - A3 * D_delta

                positions[i][d] = (X1 + X2 + X3) / 3.0
                positions[i][d] = max(LOWER_BOUND, min(UPPER_BOUND, positions[i][d]))

        if iteration % 25 == 0 or iteration == 1:
            print(
                f"Iteration {iteration:3d} | "
                f"Best Makespan: {alpha_score:6.2f} units"
            )

    machines, makespan = decode_schedule(alpha_pos)

    print("\n" + "=" * 65)
    print("OPTIMAL JOB SCHEDULE FOUND (GREY WOLF OPTIMIZER)")
    print("=" * 65)
    for m in range(NUM_MACHINES):
        assigned = ", ".join(
            f"{JOBS[j][0]} ({JOBS[j][1]:.0f})" for j in machines[m]
        )
        load = sum(JOBS[j][1] for j in machines[m])
        print(f"Machine {m + 1}        : {assigned}  | Load: {load:.0f}")
    print(f"Total Makespan   : {makespan:.2f} units")
    print(f"Best Fitness     : {alpha_score:.2f}")
    print("=" * 65)


if __name__ == "__main__":
    run_gwo_scheduling()
