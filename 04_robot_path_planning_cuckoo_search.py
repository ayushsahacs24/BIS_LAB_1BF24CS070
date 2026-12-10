import math
import random


GRID_ROWS = 10
GRID_COLS = 10
START = (0, 0)
GOAL = (9, 9)

OBSTACLES = {
    (1, 2), (1, 3), (1, 4), (2, 4), (3, 4), (4, 4), (4, 5),
    (4, 6), (5, 6), (6, 1), (6, 2), (6, 3), (7, 6), (7, 7),
    (8, 3), (8, 4), (3, 8), (4, 8), (5, 8),
}

NUM_CELLS = GRID_ROWS * GRID_COLS


def cell_index(cell: tuple[int, int]) -> int:
    return cell[0] * GRID_COLS + cell[1]


def neighbours(cell: tuple[int, int]) -> list[tuple[int, int]]:
    r, c = cell
    result = []
    for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
        nxt = (r + dr, c + dc)
        if 0 <= nxt[0] < GRID_ROWS and 0 <= nxt[1] < GRID_COLS:
            if nxt not in OBSTACLES:
                result.append(nxt)
    return result


def decode_path(priorities: list[float]) -> list[tuple[int, int]]:
    current = START
    path = [current]
    visited = {current}

    while current != GOAL:
        options = [nxt for nxt in neighbours(current) if nxt not in visited]
        if not options:
            break
        next_cell = max(options, key=lambda cell: priorities[cell_index(cell)])
        path.append(next_cell)
        visited.add(next_cell)
        current = next_cell
    return path


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def evaluate_path(priorities: list[float]) -> tuple[float, list[tuple[int, int]]]:
    path = decode_path(priorities)
    if path[-1] != GOAL:
        cost = 1000.0 + 10.0 * manhattan(path[-1], GOAL) + len(path)
        return cost, path
    return float(len(path) - 1), path


NUM_NESTS = 30
PA = 0.25
MAX_ITERATIONS = 120
ALPHA_STEP = 0.25
BETA_LEVY = 1.5
LOWER_BOUND = 0.0
UPPER_BOUND = 10.0
RANDOM_SEED = 42


def initialize_nests(num_nests: int, dim: int) -> list[list[float]]:
    return [
        [random.uniform(LOWER_BOUND, UPPER_BOUND) for _ in range(dim)]
        for _ in range(num_nests)
    ]


def levy_flight_step(dim: int, beta: float = BETA_LEVY) -> list[float]:
    numerator = math.gamma(1.0 + beta) * math.sin(math.pi * beta / 2.0)
    denominator = math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
    sigma_u = (numerator / denominator) ** (1.0 / beta)

    steps = []
    for _ in range(dim):
        u = random.gauss(0.0, sigma_u)
        v = random.gauss(0.0, 1.0)
        step = u / (abs(v) ** (1.0 / beta))
        steps.append(step)
    return steps


def clamp_vector(vec: list[float]) -> list[float]:
    return [max(LOWER_BOUND, min(UPPER_BOUND, value)) for value in vec]


def run_cuckoo_search():
    print("Name: Ayush Saha")
    print("USN: 1BF24CS070")
    print("=" * 65)
    print("Starting Robot Path Planning using Cuckoo Search...\n")

    random.seed(RANDOM_SEED)

    nests = initialize_nests(NUM_NESTS, NUM_CELLS)
    scores = [evaluate_path(nest)[0] for nest in nests]

    best_idx = min(range(NUM_NESTS), key=lambda i: scores[i])
    best_nest = nests[best_idx][:]
    best_score = scores[best_idx]

    for iteration in range(1, MAX_ITERATIONS + 1):
        i = random.randrange(NUM_NESTS)
        step = levy_flight_step(NUM_CELLS)
        new_nest = clamp_vector(
            [nests[i][d] + ALPHA_STEP * step[d] for d in range(NUM_CELLS)]
        )
        new_score, _ = evaluate_path(new_nest)

        j = random.randrange(NUM_NESTS)
        if new_score < scores[j]:
            nests[j] = new_nest
            scores[j] = new_score

        for k in range(NUM_NESTS):
            if random.random() < PA:
                nests[k] = initialize_nests(1, NUM_CELLS)[0]
                scores[k] = evaluate_path(nests[k])[0]

        best_idx = min(range(NUM_NESTS), key=lambda k: scores[k])
        if scores[best_idx] < best_score:
            best_score = scores[best_idx]
            best_nest = nests[best_idx][:]

        if iteration % 30 == 0 or iteration == 1:
            print(
                f"Iteration {iteration:3d} | "
                f"Best Path Length: {best_score:6.1f} steps"
            )

    best_cost, best_path = evaluate_path(best_nest)

    grid = [["." for _ in range(GRID_COLS)] for _ in range(GRID_ROWS)]
    for (r, c) in OBSTACLES:
        grid[r][c] = "#"
    for (r, c) in best_path:
        grid[r][c] = "*"
    grid[START[0]][START[1]] = "S"
    grid[GOAL[0]][GOAL[1]] = "G"

    print("\n" + "=" * 65)
    print("OPTIMAL ROBOT PATH FOUND (CUCKOO SEARCH)")
    print("=" * 65)
    print("Grid Map  (S = Start, G = Goal, # = Obstacle, * = Path):")
    for row in grid:
        print("  " + " ".join(row))
    print(f"Path             : {' -> '.join(str(cell) for cell in best_path)}")
    print(f"Path Length      : {len(best_path) - 1} steps")
    print(f"Best Cost        : {best_cost:.1f}")
    print("=" * 65)


if __name__ == "__main__":
    run_cuckoo_search()
