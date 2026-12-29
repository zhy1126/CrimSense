# ABM-Burglary

A standalone, rule-based city simulation adapted from [Malleson et al. (2010)](https://www.nickmalleson.co.uk/wp-content/uploads/2012/03/ceus_2010.pdf). Actors learn about homes along routine routes. A negative balance can trigger a trip with one decision based on occupancy, security and local police.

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

Use a [CrimSense city manifest](https://github.com/zhy1126/CrimSense/blob/main/docs/data-and-protocols.md#input-manifest) with local environments, geometries, residents, actors, police and config. Mobility follows [CrimeMind](https://anonymous.4open.science/r/CrimeMind-EB3E/) exploration and preferential return. The branch includes the mobility code. City data are supplied separately.

Each run writes 50 steps and `summary.json` to an empty output directory. Include `observed` and `domain` for full-domain and Best 30% scores. Hotspot recall always uses the full domain.
