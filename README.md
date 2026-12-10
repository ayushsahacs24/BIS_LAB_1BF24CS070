# Bio-Inspired Systems — Lab Record Programs

Python implementations for the Bio-Inspired Systems lab record (23CS5BSBIS),
B.M.S. College of Engineering. Each program prints the student's name and USN
in its output header.

| # | Program | Algorithm | Application |
|---|---------|-----------|-------------|
| 1 | `01_route_optimization_genetic_algorithm.py` | Genetic Algorithm | Route Optimization (8 Karnataka cities) |
| 2 | `02_rastrigin_optimization_pso.py` | Particle Swarm Optimization | Rastrigin function optimization |
| 3 | `03_exam_timetable_aco.py` | Ant Colony Optimization | Best Exam Timetable |
| 4 | `04_robot_path_planning_cuckoo_search.py` | Cuckoo Search | Robot Path Planning (10×10 grid) |
| 5 | `05_job_scheduling_gwo.py` | Grey Wolf Optimizer | Job Scheduling (minimise makespan) |
| 6 | `06_knapsack_parallel_cellular.py` | Parallel Cellular Algorithm | 0/1 Knapsack Problem |
| 7 | `07_tsp_gene_expression.py` | Gene Expression Algorithm | Travelling Salesman Problem |

## Run

All programs use only the Python standard library — no extra packages needed.

```bash
python3 01_route_optimization_genetic_algorithm.py
```

Every program uses a fixed random seed, so the output is deterministic.
