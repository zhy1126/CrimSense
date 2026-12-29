"""City input and exploration / preferential return for ABM-Burglary."""

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random

from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform


@dataclass
class Agent:
    agent_id: str
    residence: str
    events: Counter = field(default_factory=Counter)

    def __post_init__(self):
        self.current_location = self.residence
        self.visits = Counter({self.residence: 2})


def _standardize(values):
    mean = sum(values) / len(values)
    sd = (sum((x - mean) ** 2 for x in values) / len(values)) ** 0.5
    return [(x - mean) / max(sd, 1e-6) for x in values]


class City:
    """The same routine movement and event feedback in demo and city runs."""

    def __init__(self, name, files, seed):
        self.name, self.seed = name, seed
        self.observed, self.domain = files.get("observed"), files.get("domain")
        config = files.get("config", {})
        self.cfg = config.get("epr_model", config)
        env = {str(r["cbg_id"]): r for r in files["environments"]}
        self.keys = sorted(env)
        if not self.keys or set(env) != set(files["geometries"]):
            raise ValueError("Environment and geometry IDs must match")
        self.safety = self.cfg.get(
            "opportunity_scores", {k: env[k]["safety_score"] for k in self.keys}
        )
        self.activity = {}
        self.aois, self.xy = {}, {}
        # Retain the projection used in the city experiments.
        project = Transformer.from_crs(4326, 32616, always_xy=True).transform
        for k in self.keys:
            geom = shape(files["geometries"][k])
            if (
                geom.is_empty
                or not geom.is_valid
                or geom.geom_type not in ("Polygon", "MultiPolygon")
            ):
                raise ValueError(f"Invalid CBG geometry: {k}")
            self.aois[k] = {"shapely_lnglat": geom}
            self.xy[k] = transform(project, geom).centroid.coords[0][:2]
            population = max(0, env[k]["population"] or 0)
            self.activity[k] = max(
                0.1, math.log1p(env[k]["poi_count"] + population / 100)
            )
        self.bands = (
            sorted(self.keys, key=lambda k: self.safety.get(k, 0.5)),
            sorted(self.keys, key=self.activity.get, reverse=True),
        )
        seen = set()

        def population_for(role):
            people = []
            for row in files[role]:
                a = Agent(str(row["agent_id"]), str(row["residence"]))
                if a.agent_id in seen or a.residence not in env:
                    raise ValueError("Duplicate agent ID or unknown residence")
                seen.add(a.agent_id)
                people.append(a)
            return people

        self.residents = population_for("residents")
        self.criminals = population_for("actors")
        self.police = population_for("police")
        self.by_id = {a.agent_id: a for a in self.criminals}

    def _candidates(self, pool, rng, focal):
        cfg = self.cfg
        n = min(len(pool), cfg.get("candidate_pool_size", 100))
        if not focal or not cfg.get("stratified_candidates") or n < 4:
            return rng.sample(pool, n)
        available = set(pool)
        chosen = set(rng.sample(pool, n // 2))
        for rank, quota in zip(self.bands, (n // 4, n - n // 2 - n // 4)):
            band = [k for k in rank if k in available][
                : cfg.get("destination_band_size", 500)
            ]
            chosen.update(rng.sample(band, min(quota, len(band))))
        chosen.update(rng.sample(sorted(available - chosen), n - len(chosen)))
        return sorted(chosen)

    def _stop(self, a, rng, focal):
        c = self.cfg
        n = len(a.visits)
        explore = rng.random() < c.get("rho", 0.6) * n ** (-c.get("gamma", 0.21))
        if not explore and n > 1:
            keys = list(a.visits)
            weights = [float(a.visits[k]) for k in keys]
        else:
            pool = [k for k in self.keys if k not in a.visits] or self.keys
            keys = self._candidates(pool, rng, focal)
            x, y = self.xy[a.residence if focal else a.current_location]
            distances = [
                ((x - self.xy[k][0]) ** 2 + (y - self.xy[k][1]) ** 2) ** 0.5
                for k in keys
            ]
            if focal and c.get("utility_selection"):
                d = _standardize([math.log1p(v) for v in distances])
                s = _standardize([1 - self.safety.get(k, 0.5) for k in keys])
                h = _standardize([math.log1p(self.activity[k]) for k in keys])
                u = [
                    -c.get("distance_utility_weight", 1) * x1
                    + c.get("unsafe_utility_weight", 1) * x2
                    + c.get("activity_utility_weight", 1) * x3
                    for x1, x2, x3 in zip(d, s, h)
                ]
                peak, t = max(u), max(0.05, c.get("utility_temperature", 1))
                return rng.choices(keys, [math.exp((v - peak) / t) for v in u])[0]
            alpha = c.get("alpha", 0.55) + (
                c.get("criminal_alpha_boost", 0) if focal else 0
            )
            weights = [(v + 0.0001) ** (-alpha - 1) for v in distances]
        if focal:
            returning = not explore and n > 1
            scale = c.get("return_score_lambda" if returning else "score_lambda", 0)
            for i, k in enumerate(keys):
                if not returning:
                    weights[i] *= 1 + c.get("target_density_lambda", 0.8) * math.log1p(
                        self.density[k]
                    )
                weights[i] *= 1 + scale * max(0, 1 - self.safety.get(k, 1))
                weights[i] *= self.activity[k] ** c.get("activity_lambda", 0)
                if returning:
                    weights[i] *= 1 + c.get("success_return_lambda", 0) * a.events[k]
        return rng.choices(keys, weights)[0]

    def move(self, step):
        self.step = step
        for role, people in (
            ("resident", self.residents),
            ("criminal", self.criminals),
            ("police", self.police),
        ):
            if role == "criminal":
                self.density = Counter(a.current_location for a in self.residents)
            for a in people:
                label = json.dumps(
                    [self.seed, role, a.agent_id, step], separators=(",", ":")
                )
                rng = random.Random(
                    int.from_bytes(hashlib.sha256(label.encode()).digest(), "big")
                )
                if role == "police":
                    a.current_location = rng.choice(self.keys)
                else:
                    a.current_location = self._stop(a, rng, role == "criminal")
                    a.visits[a.current_location] += 1

    def record_crime(self, actor, step, cbg):
        a = self.by_id[actor]
        if step != self.step or a.current_location != cbg:
            raise ValueError("Event does not match actor position and step")
        a.events[cbg] += 1


def load_city(manifest, seed):
    path = Path(manifest)
    spec = json.loads(path.read_text())
    use = {
        "environments",
        "geometries",
        "residents",
        "actors",
        "police",
        "config",
        "observed",
        "domain",
    }
    files = {
        k: json.loads((path.parent / v).read_text())
        for k, v in spec["files"].items()
        if k in use
    }
    if "config" not in files:
        raise ValueError("City manifest requires a config file")
    return City(spec["city"], files, seed)


def demo(seed):
    """A synthetic grid for checking the pipeline without survey or city data."""
    keys = [str(i) for i in range(12)]
    files = dict(environments=[], geometries={})
    for i, k in enumerate(keys):
        x, y = i % 4, i // 4
        files["geometries"][k] = box(
            -88 + x / 64, 41 + y / 64, -88 + (x + 1) / 64, 41 + (y + 1) / 64
        )
        files["environments"].append(
            dict(cbg_id=k, population=100, poi_count=i, safety_score=0.5)
        )
    for role, n in (("residents", 48), ("actors", 24), ("police", 4)):
        files[role] = [
            dict(agent_id=f"{role}{i}", residence=keys[i % len(keys)]) for i in range(n)
        ]
    return City("demo", files, seed)
