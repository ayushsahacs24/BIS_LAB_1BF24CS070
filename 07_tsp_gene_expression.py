import math
import random


CITIES = [
    ("City_A", 0.0, 0.0),
    ("City_B", 2.0, 6.0),
    ("City_C", 5.0, 8.0),
    ("City_D", 9.0, 7.0),
    ("City_E", 10.0, 2.0),
    ("City_F", 7.0, 0.0),
    ("City_G", 4.0, 3.0),
    ("City_H", 1.0, 3.0),
]

NUM_CITIES = len(CITIES)


def euclidean_distance(c1: tuple[str, float, float], c2: tuple[str, float, float]) -> float:
    return math.hypot(c1[1] - c2[1], c1[2] - c2[2])


DISTANCE_MATRIX = [
    [euclidean_distance(CITIES[i], CITIES[j]) for j in range(NUM_CITIES)]
    for i in range(NUM_CITIES)
]


POPULATION_SIZE = 60
NUM_GENES = 3
GENE_HEAD_LENGTH = NUM_CITIES
GENE_TAIL_LENGTH = NUM_CITIES
GENE_LENGTH = GENE_HEAD_LENGTH + GENE_TAIL_LENGTH
MUTATION_RATE = 0.08
CROSSOVER_RATE = 0.80
TRANSPOSITION_RATE = 0.25
NUM_GENERATIONS = 150
TOURNAMENT_SIZE = 3
RANDOM_SEED = 42

CODON_DOMAIN = [float(i) for i in range(1, NUM_CITIES * 4 + 1)]


def create_chromosome() -> list[list[float]]:
    return [
        [random.choice(CODON_DOMAIN) for _ in range(GENE_LENGTH)]
        for _ in range(NUM_GENES)
    ]


def initialize_population(pop_size: int) -> list[list[list[float]]]:
    return [create_chromosome() for _ in range(pop_size)]


def express_genes(chromosome: list[list[float]]) -> list[int]:
    expressed_proteins = []
    for gene in chromosome:
        coding_region = gene[:GENE_HEAD_LENGTH]
        regulatory_tail = gene[GENE_HEAD_LENGTH:]

        effective_len = (int(sum(regulatory_tail)) % GENE_HEAD_LENGTH) + 1
        active_slice = coding_region[:effective_len]

        protein_vec = []
        for idx in range(NUM_CITIES):
            codon = active_slice[idx % len(active_slice)]
            modifier = regulatory_tail[idx % len(regulatory_tail)]
            protein_vec.append((codon * 1.7 + modifier * 0.3) % 100.0)
        expressed_proteins.append(protein_vec)

    combined_protein = [
        sum(expressed_proteins[g][i] for g in range(NUM_GENES))
        for i in range(NUM_CITIES)
    ]

    tour = sorted(range(NUM_CITIES), key=lambda city_idx: (combined_protein[city_idx], city_idx))
    return tour


def calculate_tour_distance(tour: list[int]) -> float:
    total = 0.0
    for i in range(len(tour)):
        u = tour[i]
        v = tour[(i + 1) % len(tour)]
        total += DISTANCE_MATRIX[u][v]
    return total


def evaluate_fitness(chromosome: list[list[float]]) -> tuple[float, float, list[int]]:
    tour = express_genes(chromosome)
    distance = calculate_tour_distance(tour)
    fitness = 1000.0 / (1.0 + distance)
    return fitness, distance, tour


def tournament_selection(
    population: list[list[list[float]]],
    fitnesses: list[float],
    k: int = TOURNAMENT_SIZE
) -> list[list[float]]:
    selected_indices = random.sample(range(len(population)), k)
    best_idx = max(selected_indices, key=lambda idx: fitnesses[idx])
    return [gene[:] for gene in population[best_idx]]


def crossover(
    parent1: list[list[float]],
    parent2: list[list[float]]
) -> tuple[list[list[float]], list[list[float]]]:
    if random.random() >= CROSSOVER_RATE:
        return [g[:] for g in parent1], [g[:] for g in parent2]

    child1 = []
    child2 = []
    for g1, g2 in zip(parent1, parent2):
        pt1 = random.randint(1, GENE_LENGTH - 2)
        pt2 = random.randint(pt1 + 1, GENE_LENGTH - 1)
        new_g1 = g1[:pt1] + g2[pt1:pt2] + g1[pt2:]
        new_g2 = g2[:pt1] + g1[pt1:pt2] + g2[pt2:]
        child1.append(new_g1)
        child2.append(new_g2)

    return child1, child2


def mutate(chromosome: list[list[float]]) -> list[list[float]]:
    for gene in chromosome:
        for i in range(GENE_LENGTH):
            if random.random() < MUTATION_RATE:
                gene[i] = random.choice(CODON_DOMAIN)

        if random.random() < TRANSPOSITION_RATE:
            frag_len = random.randint(2, max(2, GENE_HEAD_LENGTH // 2))
            src = random.randint(0, GENE_LENGTH - frag_len)
            dst = random.randint(0, GENE_HEAD_LENGTH - frag_len)
            fragment = gene[src : src + frag_len]
            gene[dst : dst + frag_len] = fragment

    return chromosome


def run_gea_tsp():
    random.seed(RANDOM_SEED)

    population = initialize_population(POPULATION_SIZE)

    best_chromosome = None
    best_fitness = -float("inf")
    best_distance = float("inf")
    best_tour = []
    print("Name: Ayush Saha")
    print("USN: 1BF24CS070")
    print("=" * 65)
    print("Starting Traveling Salesman Problem Optimization using Gene Expression Algorithm...\n")

    for generation in range(1, NUM_GENERATIONS + 1):
        evaluated = [evaluate_fitness(chrom) for chrom in population]
        fitnesses = [item[0] for item in evaluated]

        for chrom, (fit, dist, tour) in zip(population, evaluated):
            if fit > best_fitness:
                best_fitness = fit
                best_distance = dist
                best_tour = tour[:]
                best_chromosome = [gene[:] for gene in chrom]
        if generation % 30 == 0 or generation == 1:
            route_preview = " -> ".join(CITIES[idx][0] for idx in best_tour) + f" -> {CITIES[best_tour[0]][0]}"
            print(
                f"Generation {generation:3d} | "
                f"Distance: {best_distance:6.2f} | "
                f"Fitness: {best_fitness:6.4f} | "
                f"Tour: {route_preview}"
            )
        next_population = [[gene[:] for gene in best_chromosome]]

        while len(next_population) < POPULATION_SIZE:
            parent1 = tournament_selection(population, fitnesses)
            parent2 = tournament_selection(population, fitnesses)

            child1, child2 = crossover(parent1, parent2)

            child1 = mutate(child1)
            child2 = mutate(child2)

            next_population.append(child1)
            if len(next_population) < POPULATION_SIZE:
                next_population.append(child2)

        population = next_population
    start_pos = best_tour.index(0)
    ordered_tour = best_tour[start_pos:] + best_tour[:start_pos]
    final_route = " -> ".join(CITIES[idx][0] for idx in ordered_tour) + f" -> {CITIES[ordered_tour[0]][0]}"
    print("\n" + "=" * 75)
    print("OPTIMAL TSP TOUR FOUND (GENE EXPRESSION ALGORITHM)")
    print("=" * 75)
    print(f"Optimal Route      : {final_route}")
    print(f"Total Tour Distance: {best_distance:.4f}")
    print(f"Best Fitness Score : {best_fitness:.4f}")
    print("=" * 75)


if __name__ == "__main__":
    run_gea_tsp()
