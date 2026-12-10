import random
from concurrent.futures import ThreadPoolExecutor


ITEMS = [
    ("Laptop", 3, 2500),
    ("Camera", 2, 1800),
    ("Headphones", 1, 600),
    ("Drone", 4, 3200),
    ("Tablet", 2, 1400),
    ("Smartwatch", 1, 750),
    ("Projector", 5, 2900),
    ("Hard Drive", 2, 950),
    ("Microphone", 1, 500),
    ("Monitor", 6, 3600),
]

KNAPSACK_CAPACITY = 12
NUM_ITEMS = len(ITEMS)


def evaluate_knapsack(cell: list[int]) -> float:
    total_weight = 0
    total_value = 0

    for bit, (_, weight, value) in zip(cell, ITEMS):
        if bit == 1:
            total_weight += weight
            total_value += value

    if total_weight > KNAPSACK_CAPACITY:
        return -1000.0 * (total_weight - KNAPSACK_CAPACITY)

    return float(total_value)


GRID_ROWS = 6
GRID_COLS = 6
NUM_CELLS = GRID_ROWS * GRID_COLS
MAX_ITERATIONS = 80
CROSSOVER_RATE = 0.75
MUTATION_RATE = 0.08
NEIGHBORHOOD = "MOORE"
RANDOM_SEED = 42


def initialize_grid(rows: int, cols: int, num_items: int) -> list[list[list[int]]]:
    grid = []
    for _ in range(rows):
        row = []
        for _ in range(cols):
            cell = [random.choice([0, 1]) for _ in range(num_items)]
            row.append(cell)
        grid.append(row)
    return grid


def get_neighbors(r: int, c: int, rows: int, cols: int, mode: str) -> list[tuple[int, int]]:
    neighbors = []
    if mode == "VON_NEUMANN":
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:
        offsets = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        ]

    for dr, dc in offsets:
        nr = (r + dr) % rows
        nc = (c + dc) % cols
        neighbors.append((nr, nc))
    return neighbors


def update_single_cell(
    args: tuple[int, int, list[list[list[int]]], list[list[float]]]
) -> tuple[int, int, list[int]]:
    r, c, grid, fitness_grid = args
    current_cell = grid[r][c]
    current_fitness = fitness_grid[r][c]

    neighbors = get_neighbors(r, c, GRID_ROWS, GRID_COLS, NEIGHBORHOOD)
    best_nr, best_nc = max(neighbors, key=lambda pos: fitness_grid[pos[0]][pos[1]])
    best_neighbor_cell = grid[best_nr][best_nc]
    best_neighbor_fitness = fitness_grid[best_nr][best_nc]

    candidate = current_cell[:]

    if best_neighbor_fitness > current_fitness:
        if random.random() < CROSSOVER_RATE:
            cut = random.randint(1, NUM_ITEMS - 1)
            candidate = current_cell[:cut] + best_neighbor_cell[cut:]
        else:
            candidate = best_neighbor_cell[:]

    for i in range(NUM_ITEMS):
        if random.random() < MUTATION_RATE:
            candidate[i] = 1 - candidate[i]

    if evaluate_knapsack(candidate) >= current_fitness:
        return r, c, candidate
    return r, c, current_cell[:]


def run_parallel_cellular_knapsack():
    random.seed(RANDOM_SEED)

    grid = initialize_grid(GRID_ROWS, GRID_COLS, NUM_ITEMS)

    best_solution = None
    best_fitness = -float("inf")

    print("Name: Ayush Saha")
    print("USN: 1BF24CS070")
    print("=" * 65)
    print("Starting 0/1 Knapsack Optimization using Parallel Cellular Algorithm...\n")

    with ThreadPoolExecutor() as executor:
        for iteration in range(1, MAX_ITERATIONS + 1):
            coords = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]
            flat_cells = [grid[r][c] for r, c in coords]
            flat_fitness = list(executor.map(evaluate_knapsack, flat_cells))

            fitness_grid = [[0.0] * GRID_COLS for _ in range(GRID_ROWS)]
            for (r, c), fit in zip(coords, flat_fitness):
                fitness_grid[r][c] = fit
                if fit > best_fitness:
                    best_fitness = fit
                    best_solution = grid[r][c][:]

            tasks = [(r, c, grid, fitness_grid) for r, c in coords]
            updated_results = list(executor.map(update_single_cell, tasks))

            next_grid = [[None] * GRID_COLS for _ in range(GRID_ROWS)]
            for r, c, new_cell in updated_results:
                next_grid[r][c] = new_cell

            grid = next_grid

            if iteration % 20 == 0 or iteration == 1:
                weight_used = sum(
                    ITEMS[i][1] for i in range(NUM_ITEMS) if best_solution[i] == 1
                )
                print(
                    f"Iteration {iteration:3d} | "
                    f"Best Value: ${best_fitness:7.2f} | "
                    f"Weight Used: {weight_used:2d}/{KNAPSACK_CAPACITY} kg"
                )

    selected_items = [ITEMS[i] for i in range(NUM_ITEMS) if best_solution[i] == 1]
    total_weight = sum(item[1] for item in selected_items)
    total_value = sum(item[2] for item in selected_items)

    print("\n" + "=" * 65)
    print("OPTIMAL KNAPSACK SOLUTION FOUND (PARALLEL CELLULAR ALGORITHM)")
    print("=" * 65)
    print(f"Binary Chromosome   : {best_solution}")
    print(f"Total Weight Used   : {total_weight} / {KNAPSACK_CAPACITY} kg")
    print(f"Total Profit Value  : ${total_value}")
    print("-" * 65)
    print("Selected Items:")
    for name, weight, value in selected_items:
        print(f"  - {name:<12} | Weight: {weight} kg | Value: ${value}")
    print("=" * 65)


if __name__ == "__main__":
    run_parallel_cellular_knapsack()
