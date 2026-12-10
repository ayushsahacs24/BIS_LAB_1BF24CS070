import random


EXAMS = ["CS101", "CS102", "CS103", "CS104", "CS105", "CS106"]
SLOTS = ["Mon AM", "Mon PM", "Tue AM", "Tue PM", "Wed AM"]

STUDENT_ENROLLMENTS = {
    "CS101": {"S01", "S02", "S03", "S04", "S05"},
    "CS102": {"S02", "S03", "S06", "S07"},
    "CS103": {"S04", "S05", "S08", "S09", "S10"},
    "CS104": {"S01", "S06", "S08", "S11"},
    "CS105": {"S07", "S09", "S10", "S12"},
    "CS106": {"S03", "S05", "S11", "S12"},
}


def build_conflict_matrix(exams: list[str], enrollments: dict[str, set[str]]) -> list[list[int]]:
    n = len(exams)
    matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i][j] = len(enrollments[exams[i]] & enrollments[exams[j]])
    return matrix


CONFLICT_MATRIX = build_conflict_matrix(EXAMS, STUDENT_ENROLLMENTS)


def evaluate_timetable(schedule: list[int], conflict_matrix: list[list[int]]) -> tuple[float, int, int]:
    hard_clashes = 0
    consecutive_penalties = 0
    n = len(schedule)

    for i in range(n):
        for j in range(i + 1, n):
            shared_students = conflict_matrix[i][j]
            if shared_students > 0:
                slot_diff = abs(schedule[i] - schedule[j])
                if slot_diff == 0:
                    hard_clashes += shared_students
                elif slot_diff == 1:
                    consecutive_penalties += shared_students

    total_penalty = (1000.0 * hard_clashes) + (10.0 * consecutive_penalties)
    return total_penalty, hard_clashes, consecutive_penalties


NUM_ANTS = 30
MAX_ITERATIONS = 100
ALPHA = 1.0
BETA = 2.5
RHO = 0.20
INITIAL_PHEROMONE = 1.0
Q = 100.0
RANDOM_SEED = 42


def calculate_heuristic(
    exam_idx: int,
    candidate_slot: int,
    partial_schedule: list[int],
    conflict_matrix: list[list[int]]
) -> float:
    added_penalty = 0.0
    for assigned_exam, assigned_slot in enumerate(partial_schedule):
        shared_students = conflict_matrix[exam_idx][assigned_exam]
        if shared_students > 0:
            slot_diff = abs(candidate_slot - assigned_slot)
            if slot_diff == 0:
                added_penalty += 1000.0 * shared_students
            elif slot_diff == 1:
                added_penalty += 10.0 * shared_students
    return 1.0 / (1.0 + added_penalty)


def construct_ant_solution(
    pheromones: list[list[float]],
    conflict_matrix: list[list[int]]
) -> list[int]:
    num_exams = len(EXAMS)
    num_slots = len(SLOTS)
    schedule = []

    for exam_idx in range(num_exams):
        probabilities = []
        for slot_idx in range(num_slots):
            tau = pheromones[exam_idx][slot_idx] ** ALPHA
            eta = calculate_heuristic(exam_idx, slot_idx, schedule, conflict_matrix) ** BETA
            probabilities.append(tau * eta)

        total_prob = sum(probabilities)
        if total_prob == 0:
            chosen_slot = random.randrange(num_slots)
        else:
            r = random.random() * total_prob
            cumulative = 0.0
            chosen_slot = num_slots - 1
            for slot_idx, prob in enumerate(probabilities):
                cumulative += prob
                if r <= cumulative:
                    chosen_slot = slot_idx
                    break

        schedule.append(chosen_slot)

    return schedule


def update_pheromones(
    pheromones: list[list[float]],
    ant_solutions: list[tuple[list[int], float]]
):
    num_exams = len(EXAMS)
    num_slots = len(SLOTS)

    for i in range(num_exams):
        for s in range(num_slots):
            pheromones[i][s] *= (1.0 - RHO)
            pheromones[i][s] = max(pheromones[i][s], 1e-6)

    for schedule, penalty in ant_solutions:
        deposit = Q / (1.0 + penalty)
        for exam_idx, slot_idx in enumerate(schedule):
            pheromones[exam_idx][slot_idx] += deposit

def run_aco():
    random.seed(RANDOM_SEED)

    num_exams = len(EXAMS)
    num_slots = len(SLOTS)

    pheromones = [[INITIAL_PHEROMONE for _ in range(num_slots)] for _ in range(num_exams)]

    best_schedule = None
    best_penalty = float("inf")
    best_clashes = 0
    best_consecutive = 0
    print("Name: Ayush Saha")
    print("USN: 1BF24CS070")
    print("=" * 65)
    print("Starting Exam Timetable Optimization using Ant Colony Optimization...\n")
    for iteration in range(1, MAX_ITERATIONS + 1):
        ant_solutions = []

        for _ in range(NUM_ANTS):
            schedule = construct_ant_solution(pheromones, CONFLICT_MATRIX)
            penalty, clashes, consecutive = evaluate_timetable(schedule, CONFLICT_MATRIX)
            ant_solutions.append((schedule, penalty))
            if penalty < best_penalty:
                best_penalty = penalty
                best_schedule = schedule[:]
                best_clashes = clashes
                best_consecutive = consecutive
        update_pheromones(pheromones, ant_solutions)
        if iteration % 20 == 0 or iteration == 1:
            print(
                f"Iteration {iteration:3d} | "
                f"Hard Clashes: {best_clashes} | "
                f"Back-to-Back Conflicts: {best_consecutive} | "
                f"Total Penalty: {best_penalty:.2f}"
            )

    print("\n" + "=" * 65)
    print("OPTIMAL EXAM TIMETABLE FOUND")
    print("=" * 65)
    for exam_idx, slot_idx in enumerate(best_schedule):
        print(f"Exam {EXAMS[exam_idx]} -> {SLOTS[slot_idx]}")
    print("-" * 65)
    print(f"Hard Clashes (Same Slot)      : {best_clashes}")
    print(f"Soft Conflicts (Adjacent Slot): {best_consecutive}")
    print(f"Total Penalty Score           : {best_penalty:.2f}")
    print("=" * 65)

if __name__ == "__main__":
    run_aco()
