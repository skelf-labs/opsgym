"""Task families. Importing this package registers every family, in this order."""

from . import jobshop, cvrp, knapsack, rostering, batching, jobshop_repair, roster_repair, vrptw  # noqa: F401

#: Released families. vrptw is available for generation and feasibility checks only.
FAMILIES = (
    "jobshop",
    "cvrp",
    "knapsack",
    "rostering",
    "order_batching",
    "jobshop_repair",
    "roster_repair",
)
