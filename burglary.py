"""Household burglary decisions adapted from Malleson, Heppenstall and See (2010)."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial.distance import cdist

from city import demo, load_city
from spatial import evaluate_counts

RECOVERY_STEPS = 7


def _stream(*parts):
    key = repr(("MHS2010-v1", *parts)).encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


class Routes:
    def __init__(self, aois):
        self.keys = sorted(aois)
        self.index = {key: i for i, key in enumerate(self.keys)}
        polygons = [aois[k]["shapely_lnglat"] for k in self.keys]
        xy = shapely.get_coordinates(shapely.centroid(polygons))
        xy[:, 0] *= math.cos(math.radians(np.mean(xy[:, 1])))
        distance = cdist(xy, xy) * 111195.0
        np.fill_diagonal(distance, np.inf)
        if np.any(distance == 0):
            raise ValueError("Route construction requires distinct CBG centroids")

        i, j = shapely.STRtree(polygons).query(polygons, predicate="intersects")
        adjacency = np.zeros_like(distance)
        adjacency[i, j] = distance[i, j]
        np.fill_diagonal(adjacency, 0)
        count, labels = connected_components(csr_matrix(adjacency), directed=False)

        # Bridge disconnected components by the closest pair of centroids.
        for _ in range(count - 1):
            distance[labels[:, None] == labels[None, :]] = np.inf
            a, b = np.unravel_index(distance.argmin(), distance.shape)
            adjacency[a, b] = adjacency[b, a] = distance[a, b]
            labels[labels == labels[b]] = labels[a]

        _, self.previous = dijkstra(
            csr_matrix(adjacency), directed=False, return_predecessors=True
        )

    def path(self, origin, destination):
        start, end = self.index[origin], self.index[destination]
        path = [destination]
        while start != end:
            end = self.previous[start, end]
            if end < 0:
                raise ValueError("Unreachable CBG")
            path.append(self.keys[end])
        return path[::-1]


class Houses:
    """Each resident represents one home in their residential CBG."""

    def __init__(self, residents):
        self.address = {r.agent_id: r.residence for r in residents}
        self.by_cbg = defaultdict(list)
        for house, cbg in self.address.items():
            self.by_cbg[cbg].append(house)
        self.direct = dict.fromkeys(self.address, 0.0)
        self.nearby = dict.fromkeys(self.address, 0.0)

    def sample(self, cbg, rng):
        homes = self.by_cbg.get(cbg)
        return rng.choice(homes) if homes else None

    def level(self, house):
        # Attractiveness and security share the same post-event trajectory.
        return 1.0 + max(self.direct[house], 0.5 * self.nearby[house])

    def incident(self, house):
        self.direct[house] = 1.0
        for other in self.by_cbg[self.address[house]]:
            if other != house:
                self.nearby[other] = 1.0

    def advance(self):
        decay = 1.0 / RECOVERY_STEPS
        for house in self.address:
            direct, nearby = self.direct[house], self.nearby[house]
            self.direct[house] = (
                round(direct - decay, 12) if direct > decay + 1e-10 else 0.0
            )
            self.nearby[house] = nearby - decay if nearby > decay + 1e-10 else 0.0


class Burglary:
    """A separate household search after each routine movement step."""

    def __init__(self, city, world, routes):
        self.city = city
        self.world = world
        self.routes = routes
        self.houses = Houses(world.residents)
        actors = [a.agent_id for a in world.criminals]
        self.memory = {a: {} for a in actors}
        self.balance = dict.fromkeys(actors, 0.0)
        self.order = _stream(city, world.seed, "order")
        self.streams = {
            a: tuple(
                _stream(city, world.seed, a, task)
                for task in ("employment", "routine", "trip", "decision")
            )
            for a in actors
        }

    def step(self, step):
        self.houses.advance()
        self.patrol = Counter(p.current_location for p in self.world.police)
        self.occupied = {
            r.agent_id
            for r in self.world.residents
            if r.current_location == r.residence
        }
        # Within a step, later actors can see changes made by earlier actors.
        order = list(self.world.criminals)
        self.order.shuffle(order)
        return [self._act(actor, step) for actor in order]

    def _act(self, actor, step):
        key, stop = actor.agent_id, actor.current_location
        wage, walk, trip, decision = self.streams[key]
        homes, memory = self.houses, self.memory[key]
        for cbg in self.routes.path(actor.residence, stop):
            house = homes.sample(cbg, walk)
            if house is not None:
                memory[house] = homes.level(house)

        income = 2.0 * wage.random()
        self.balance[key] += income - 1.0
        row = dict(
            city=self.city,
            method="abm_burglary",
            seed=self.world.seed,
            step=step,
            actor=key,
            location=stop,
            routine_stop=stop,
            income=income,
            balance=self.balance[key],
            intended=None,
            opportunity=False,
            crime=False,
            target=None,
        )
        if self.balance[key] >= 0 or not memory:
            return row

        goal = trip.choices(list(memory), weights=list(memory.values()), k=1)[0]
        row["intended"] = goal
        destination = homes.address[goal]
        # Compare exact ranks in 1/14 increments to avoid floating-point ties.
        scale = 2 * RECOVERY_STEPS
        threshold = round(scale * memory[goal])
        for cbg in self.routes.path(stop, destination):
            house = goal if cbg == destination else homes.sample(cbg, trip)
            if house is None:
                continue
            level = memory[house] = homes.level(house)
            vacant = house not in self.occupied
            if house != goal and (not vacant or round(scale * level) <= threshold):
                continue

            # A trip ends at its first qualifying alternative or the intended home.
            police = self.patrol[cbg]
            draw = decision.random()
            row.update(
                candidate=house,
                candidate_cbg=cbg,
                opportunity=vacant,
                police_count=police,
                security=level,
                draw=draw,
            )
            if vacant and draw < 1.0 / (1.0 + level + police):
                # Record the visit at the home, then return to the routine stop.
                actor.current_location = cbg
                try:
                    self.world.record_crime(key, step, cbg)
                finally:
                    actor.current_location = stop
                homes.incident(house)
                memory[house] = homes.level(house)
                self.balance[key] += 1.0
                row.update(
                    crime=True, target=house, location=cbg, balance=self.balance[key]
                )
            break
        return row


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def run(world, output, steps=50):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    model = Burglary(world.name, world, Routes(world.aois))
    method, seed = "abm_burglary", world.seed
    write(
        output / "experiment.json",
        dict(
            city=world.name,
            config=dict(experiment="city", seeds=[seed], methods=[method], steps=steps),
            prompt_version=None,
            execution_mode="offline",
        ),
    )
    counts = Counter()
    for step in range(steps):
        world.move(step)
        rows = model.step(step)
        counts.update(row["location"] for row in rows if row["crime"])
        write(output / str(seed) / method / f"{step:03}.json", dict(rows=rows))
    summary = dict(
        city=world.name,
        seed=seed,
        method=method,
        crimes=sum(counts.values()),
        counts=dict(counts),
    )
    if world.observed is not None and world.domain is not None:
        summary["spatial"] = evaluate_counts(
            summary["counts"], world.observed, world.domain
        )
    write(output / "summary.json", [summary])
    print(f"{world.name} / seed {seed} / {steps} steps / {summary['crimes']} events")
    print(output / "summary.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ABM-Burglary offline.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Use a synthetic grid")
    source.add_argument("--inputs", type=Path, help="Path to a city manifest")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    world = demo(args.seed) if args.demo else load_city(args.inputs, args.seed)
    run(world, args.output)
