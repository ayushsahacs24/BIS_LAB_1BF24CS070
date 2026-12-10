import math
import random


def rastrigin_function(position: list[float]) -> float:
    n = len(position)
    return 10.0 * n + sum(
        (x ** 2) - 10.0 * math.cos(2.0 * math.pi * x) for x in position
    )


NUM_PARTICLES = 40
MAX_ITERATIONS = 150
INERTIA_WEIGHT = 0.72
COGNITIVE_COEFF = 1.49
SOCIAL_COEFF = 1.49
BOUNDS = (-5.12, 5.12)
RANDOM_SEED = 42


def initialize_particles(num_particles: int, bounds: tuple[float, float]):
    low, high = bounds
    positions = []
    velocities = []
    for _ in range(num_particles):
        pos = [random.uniform(low, high), random.uniform(low, high)]
        vel = [random.uniform(-1.0, 1.0), random.uniform(-1.0, 1.0)]
        positions.append(pos)
        velocities.append(vel)
    return positions, velocities


def run_pso():
    print("Name: Ayush Saha")
    print("USN: 1BF24CS070")
    print("=" * 65)
    print("Starting Particle Swarm Optimization for Rastrigin's Function...\n")

    random.seed(RANDOM_SEED)

    positions, velocities = initialize_particles(NUM_PARTICLES, BOUNDS)

    pbest_positions = [pos[:] for pos in positions]
    pbest_scores = [rastrigin_function(pos) for pos in positions]

    best_idx = min(range(NUM_PARTICLES), key=lambda i: pbest_scores[i])
    gbest_position = pbest_positions[best_idx][:]
    gbest_score = pbest_scores[best_idx]

    for iteration in range(1, MAX_ITERATIONS + 1):
        for i in range(NUM_PARTICLES):
            score = rastrigin_function(positions[i])

            if score < pbest_scores[i]:
                pbest_scores[i] = score
                pbest_positions[i] = positions[i][:]

            if score < gbest_score:
                gbest_score = score
                gbest_position = positions[i][:]

        for i in range(NUM_PARTICLES):
            for d in range(2):
                r1 = random.random()
                r2 = random.random()
                cognitive = COGNITIVE_COEFF * r1 * (pbest_positions[i][d] - positions[i][d])
                social = SOCIAL_COEFF * r2 * (gbest_position[d] - positions[i][d])
                velocities[i][d] = INERTIA_WEIGHT * velocities[i][d] + cognitive + social

                positions[i][d] += velocities[i][d]
                positions[i][d] = max(BOUNDS[0], min(BOUNDS[1], positions[i][d]))

        if iteration % 30 == 0 or iteration == 1:
            print(
                f"Iteration {iteration:3d} | "
                f"Best Position: ({gbest_position[0]:8.5f}, {gbest_position[1]:8.5f}) | "
                f"f(x, y): {gbest_score:.8f}"
            )

    print("\n" + "=" * 65)
    print("OPTIMAL SOLUTION FOUND FOR RASTRIGIN'S FUNCTION")
    print("=" * 65)
    print(f"Optimal (x, y)     : ({gbest_position[0]:.6f}, {gbest_position[1]:.6f})")
    print(f"Minimum Value f(x,y): {gbest_score:.10f}")
    print("=" * 65)


if __name__ == "__main__":
    run_pso()
