# ABM-Burglary

A standalone, rule-based city simulation adapted from [Malleson et al. (2010)](https://www.nickmalleson.co.uk/wp-content/uploads/2012/03/ceus_2010.pdf).

## How one simulation step works

| Stage | Rule |
| --- | --- |
| Routine movement | The agent explores a new location or revisits a familiar one using [CrimeMind](https://anonymous.4open.science/r/CrimeMind-EB3E/)'s exploration and preferential return (EPR) model. |
| Home discovery | Along the route, the agent observes one random home per residential census block group (CBG) and remembers its attractiveness. |
| Financial need | The agent draws income uniformly from `[0, 2)` and spends 1 unit. Only a negative balance triggers a search. |
| Target selection | The agent selects a known home based on its remembered attractiveness and may switch to a more attractive home along the way. |
| Burglary decision | The agent makes one decision per trip based on whether the resident is in their home CBG, the home's security level and the local police count. |
| State update | A burglary earns 1 unit. Security and attractiveness rise at the affected home and, to a lesser extent, at other homes in the same CBG. These effects fade over seven steps. |

The simulation uses the police count in the selected home's CBG and records any burglary there. The agent then returns to the routine stop.

## Quick start

Python 3.11+ on CPU. The demo uses a synthetic grid and needs no external data.

```bash
python -m pip install -r requirements.txt
python burglary.py --demo
```

## City run

```bash
python burglary.py --inputs chicago.json --seed 42 --output outputs/chicago
```

Use a [CrimSense city manifest](https://github.com/zhy1126/CrimSense/blob/main/docs/data-and-protocols.md#input-manifest) with local environments, geometries, residents, actors, police and config. The branch includes the mobility code. City data are supplied separately.

Each run writes 50 steps and `summary.json` to an empty output directory. Include `observed` and `domain` for full-domain and Best 30% scores. Hotspot recall always uses the full domain.
