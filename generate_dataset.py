"""
Earthquake Building Damage Grade — synthetic dataset generator.
Schema mirrors the real 'Earthquake - Gorkha, Nepal 2015' competition:
  - 38 building/geo features
  - target: damage_grade (1 = low, 2 = medium, 3 = high)

The data is SYNTHETIC but built around a physically-motivated latent
"structural vulnerability" score, so an ML model can genuinely learn the
signal (not noise). To use the REAL Kaggle data, just drop the official
train.csv in place of generated_data/train.csv and keep the same columns.
"""
import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 9000

# ---------- categorical value pools (real schema codes) ----------
land_surface = ['t', 'o', 's']                     # t=flat, o=slope, s=hill
foundation   = ['r', 'h', 'w', 'u', 'x']          # r=rubble, h=horse, w=wood, u=unreinforced brick, x=other
roof         = ['n', 'q', 'x']                     # n=normal, q=undefined, x=other
ground_floor = ['f', 'm', 's', 'v', 'x', 'z']
other_floor  = ['j', 'h', 's', 'l', 'x']
position     = ['j', 'o', 's', 't']                # j=jammed, o=not, s=separated, t=touching
plan_cfg     = ['a', 'c', 'd', 'f', 'm', 'n', 'o', 'q', 's', 'u', 'x']
legal        = ['v', 'h', 'r', 'a', 'w', 'l']

# structural quality tiers for the superstructure one-hot group
super_names = [
    'has_superstructure_adobe_mud',
    'has_superstructure_mud_mortar_stone',
    'has_superstructure_stone_flag',
    'has_superstructure_cement_mortar_stone',
    'has_superstructure_mud_mortar_brick',
    'has_superstructure_cement_mortar_brick',
    'has_superstructure_timber',
    'has_superstructure_bamboo',
    'has_superstructure_rc_non_engineered',
    'has_superstructure_rc_engineered',
    'has_superstructure_other',
]
secondary_names = [
    'has_secondary_use_agriculture',
    'has_secondary_use_hotel',
    'has_secondary_use_rental',
    'has_secondary_use_institution',
    'has_secondary_use_school',
    'has_secondary_use_industry',
    'has_secondary_use_health_post',
    'has_secondary_use_gov_office',
    'has_secondary_use_police',
    'has_secondary_use_other',
]

def pick(pool, p=None):
    return RNG.choice(pool, size=N, p=p)

df = pd.DataFrame()
df['building_id'] = np.arange(1, N + 1)
df['geo_level_1_id'] = RNG.integers(0, 30, N)
df['geo_level_2_id'] = RNG.integers(0, 1200, N)
df['geo_level_3_id'] = RNG.integers(0, 3000, N)
df['count_floors_pre_eq'] = RNG.integers(1, 9, N)
df['age'] = RNG.integers(0, 100, N)
df['area_percentage'] = RNG.integers(5, 100, N)
df['height_percentage'] = RNG.integers(5, 100, N)
df['land_surface_condition'] = pick(land_surface, [0.6, 0.3, 0.1])
df['foundation_type'] = pick(foundation, [0.45, 0.2, 0.15, 0.15, 0.05])
df['roof_type'] = pick(roof, [0.8, 0.15, 0.05])
df['ground_floor_type'] = pick(ground_floor)
df['other_floor_type'] = pick(other_floor)
df['position'] = pick(position, [0.2, 0.4, 0.2, 0.2])
df['plan_configuration'] = pick(plan_cfg)
df['legal_ownership_status'] = pick(legal, [0.4, 0.2, 0.15, 0.1, 0.1, 0.05])

# ---------- one-hot structural groups ----------
for n in super_names:
    df[n] = 0
for n in secondary_names:
    df[n] = 0

# assign exactly one primary superstructure type, weighted by quality
super_weights = np.array([0.18, 0.16, 0.08, 0.10, 0.12, 0.10, 0.07, 0.06, 0.07, 0.04, 0.02])
super_idx = RNG.choice(len(super_names), size=N, p=super_weights)
for i, n in enumerate(super_names):
    df.loc[super_idx == i, n] = 1

# secondary uses (mostly none)
sec_mask = RNG.random(N) < 0.45
for n in secondary_names:
    df.loc[sec_mask & (RNG.random(N) < 0.15), n] = 1
df['has_secondary_use'] = (df[secondary_names].sum(axis=1) > 0).astype(int)

df['count_families'] = RNG.integers(1, 8, N)

# ---------- latent vulnerability -> damage grade ----------
# quality score from superstructure (engineered RC best, adobe mud worst)
quality = (
    3 * df['has_superstructure_rc_engineered'] +
    2 * df['has_superstructure_rc_non_engineered'] +
    1.5 * df['has_superstructure_cement_mortar_brick'] +
    1.0 * df['has_superstructure_cement_mortar_stone'] +
    -1.0 * df['has_superstructure_mud_mortar_brick'] +
    -2.0 * df['has_superstructure_mud_mortar_stone'] +
    -3.0 * df['has_superstructure_adobe_mud'] +
    -1.5 * df['has_superstructure_bamboo'] +
    -1.0 * df['has_superstructure_timber']
)
# load / height stress
stress = (
    0.25 * df['count_floors_pre_eq'] +
    0.03 * df['age'] +
    0.015 * (100 - df['area_percentage']) +
    0.02 * df['height_percentage'] +
    0.8 * (df['land_surface_condition'] == 's').astype(int) +
    0.4 * (df['land_surface_condition'] == 'o').astype(int) +
    0.6 * (df['foundation_type'] == 'r').astype(int) +
    0.3 * (df['position'] == 'j').astype(int)
)
risk = (stress - quality) + RNG.normal(0, 1.5, N)
# map to grades
# realistic distribution: ~58% low (1), ~35% medium (2), ~7% severe (3)
grade = np.where(risk < 6.2, 1, np.where(risk < 10.0, 2, 3))
df['damage_grade'] = grade

os.makedirs('generated_data', exist_ok=True)
df.to_csv('generated_data/train.csv', index=False)

# a small held-out sample for live demo predictions
demo = df.sample(8, random_state=7).drop(columns=['damage_grade'])
demo.to_csv('generated_data/demo_input.csv', index=False)

print('train.csv rows =', len(df))
print(df['damage_grade'].value_counts().sort_index())
print('columns =', len(df.columns))
