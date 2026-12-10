import random


CITIES = [
    ("Bengaluru", (0.0, 0.0)),
    ("Mysuru", (140.0, 40.0)),
    ("Tumakuru", (70.0, 60.0)),
    ("Hassan", (110.0, 110.0)),
    ("Mangaluru", (60.0, 190.0)),
    ("Shivamogga", (150.0, 180.0)),
    ("Chitradurga", (130.0, 90.0)),
    ("Kolar", (60.0, 20.0)),
]

NUM_CITIES = len(CITIES)

DISTANCE = [[0.0] * NUM_CITIES for _ in range(NUM_CITIES)]
for i in range(NUM_CITIES):
    for j in range(NUM_CITIES):
        x1, y1 = CITIES[i][1]
        x2, y2 = CITIES[j][1]
        DISTANCE[i][j] = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


def route_distance(route: list[int]) -> float:
    total = 0.0
    for k in range(len(route) - 1):
        total += DISTANCE[route[k]][route[k + 1]]
    total += DISTANCE[route[-1]][route[0]]
    return total


def fitness_function(route: list[int]) -> float:
    return 1000.0 / (1.0 + route_distance(route))


POPULATION_SIZE = 50
MUTATION_RATE = 0.15
CROSSOVER_RATE = 0.80
NUM_GENERATIONS = 100
TOURNAMENT_SIZE = 3
RANDOM_SEED = 42


def create_individual() -> list[int]:
    individual = list(range(NUM_CITIES))
    random.shuffle(individual)
    return individual


def create_initial_population(pop_size: int) -> list[list[int]]:
    return [create_individual() for _ in range(pop_size)]


def evaluate_population(population: list[list[int]]) -> list[float]:
    return [fitness_function(ind) for ind in population]


def tournament_selection(
    population: list[list[int]],
    fitnesses: list[float],
    k: int = TOURNAMENT_SIZE
) -> list[int]:
    selected_indices = random.sample(range(len(population)), k)
    best_idx = max(selected_indices, key=lambda idx: fitnesses[idx])
    return population[best_idx][:]


def crossover(
    parent1: list[int],
    parent2: list[int],
    crossover_rate: float = CROSSOVER_RATE
) -> tuple[list[int], list[int]]:
    if random.random() < crossover_rate:
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))
        child1 = [-1] * size
        child1[start:end] = parent1[start:end]
        fill = [gene for gene in parent2 if gene not in child1]
        pos = 0
        for i in range(size):
            if child1[i] == -1:
                child1[i] = fill[pos]
                pos += 1
        child2 = [-1] * size
        child2[start:end] = parent2[start:end]
        fill = [gene for gene in parent1 if gene not in child2]
        pos = 0
        for i in range(size):
            if child2[i] == -1:
                child2[i] = fill[pos]
                pos += 1
        return child1, child2
    return parent1[:], parent2[:]


def mutate(
    individual: list[int],
    mutation_rate: float = MUTATION_RATE
) -> list[int]:
    if random.random() < mutation_rate:
        i, j = random.sample(range(len(individual)), 2)
        individual[i], individual[j] = individual[j], individual[i]
    return individual


def run_genetic_algorithm():
    print("Name: Ayush Saha")
    print("USN: 1BF24CS070")
    print("=" * 65)
    print("Starting Route Optimization using Genetic Algorithm...\n")

    random.seed(RANDOM_SEED)

    population = create_initial_population(POPULATION_SIZE)
    best_route = None
    best_fitness = -1.0

    for generation in range(1, NUM_GENERATIONS + 1):
        fitnesses = evaluate_population(population)

        gen_best_idx = max(range(POPULATION_SIZE), key=lambda i: fitnesses[i])
        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = fitnesses[gen_best_idx]
            best_route = population[gen_best_idx][:]

        if generation % 25 == 0 or generation == 1:
            print(
                f"Generation {generation:3d} | "
                f"Best Distance: {route_distance(best_route):8.2f} km"
            )

        next_population = [best_route[:]]
        while len(next_population) < POPULATION_SIZE:
            parent1 = tournament_selection(population, fitnesses)
            parent2 = tournament_selection(population, fitnesses)
            child1, child2 = crossover(parent1, parent2)
            next_population.append(mutate(child1))
            if len(next_population) < POPULATION_SIZE:
                next_population.append(mutate(child2))
        population = next_population

    best_distance = route_distance(best_route)
    route_names = " -> ".join(CITIES[idx][0] for idx in best_route)
    route_names += f" -> {CITIES[best_route[0]][0]}"

    print("\n" + "=" * 65)
    print("OPTIMAL ROUTE FOUND (GENETIC ALGORITHM)")
    print("=" * 65)
    print(f"Optimal Route      : {route_names}")
    print(f"Total Route Length : {best_distance:.2f} km")
    print(f"Best Fitness Score : {best_fitness:.4f}")
    print("=" * 65)


if __name__ == "__main__":
    run_genetic_algorithm()
