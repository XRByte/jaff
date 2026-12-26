---
tags:
    - User-guide
    - Reaction
---

# Reactions

When a [`Network`](network.md) is loaded, every line of the network file becomes
a structured object. They are produced by the parser and can be accessed through
`Network.reactions`. This page is about what `Network.reactions` actually
contains and how to use it.

As with [species](species.md), there are **two layers**:

- a single `Reaction` — one chemical transformation, carrying its reactants,
  products, symbolic rate, temperature bounds, and energy budget;
- the **`Reactions` Catalogue** — the ordered, doubly-keyed collection that holds
  every `Reaction` in the network and lets you query them in bulk.

`net.reactions` _is_ the Catalogue. Indexing into it hands you one `Reaction`.
The running example throughout is the **hydrogen photo-ionization network** — two
reactions, one of each interesting kind: a photo-ionization and its inverse
recombination.

```python
from jaff import Network

net = Network("networks/h_photoionization/h_photo.jet")

net.reactions.count  # 2
net.reactions.verbatim()  # ['H + _PHOTON -> H+ + e-', 'H+ + e- -> H']
```

<!-- prettier-ignore -->
!!! note "The `_PHOTON` pseudo-species"
    The photo-ionization reads `H + _PHOTON -> H+ + e-`, not `H -> H+ + e-`.
    `_PHOTON` is a **special pseudo-species** (its name starts with `_`) that
    marks the driving photon; cosmic-ray reactions carry `_CR` likewise. These
    pseudo-species give a photo/CR reaction its distinct identity and
    serialization, but they are **not** real species — they are excluded from
    the kinetics and the integrated ODE state, and never appear in
    `net.species`. A **catalyst** such as `@GRAIN` is special in the same way
    (see [Where a reaction happens](#where-a-reaction-happens)). See
    [reaction categories](#reaction-categories).

---

## The two layers

A `Reaction` knows about _itself_ — which species go in, which come out, how
fast it proceeds, and how much energy it releases. It does not know its place in
the network or how it couples to other reactions; that context belongs to the
catalogue.

The `Reactions` catalogue knows about _the set_ — ordering (each reaction's
`catalogue_index`), two ways to look a reaction up, and how to project any
per-reaction attribute into a flat array for the solver and code generator.

```text
net.reactions                       ← the Reactions catalogue (the set)
  ├── net.reactions[0]  → Reaction  ← one transformation (H + _PHOTON -> H+ + e-)
  └── net.reactions[1]  → Reaction  ← one transformation (H+ + e- -> H)
```

Everything below follows that seam: the individual reaction first, then the
catalogue, with the symbolic rate and the two notions of "same reaction" as the
ideas to hold onto.

---

## The individual `Reaction`

### The rate is symbolic, not a number

The single most important thing about a `Reaction` is that its
`rate.coefficient` is a **SymPy expression**, not a float. It is a formula in the gas temperature
`tgas` (and possibly other symbols like `crate`, `av`, `ntot`), frozen at load
time but not yet evaluated.

```python
rec = net.reactions[1]  # H+ + e- -> H  (recombination)
rec.rate.coefficient  # 2.63e-13/(tgas/10000.0)**0.7
rec.rate.expanded  # 1.65941781598291e-10*nden[1]*nden[2]/tgas**0.7
rec.rate.reduced  # krate[1]*nden[1]*nden[2]
```

`rec.rate` holds the rate per unit volume in two forms: `expanded` writes the
coefficient out, `reduced` keeps it as the symbol `krate[r]` (`r` is the reaction's
position in `net.reactions`). The equation builders (`net.kinetics.odes`,
`net.thermodynamics.dEdt_tot()`, `net.radiation.odes`, ...) take a `form` argument,
`"expanded"` by default; the reduced form lets generated code **compute each
coefficient once** and reuse it.

Because the rate is symbolic, a single reaction can be turned into **many concrete
forms on demand** — differentiated, compiled to six languages, or plotted:

```python
import sympy

rec.get_sympy()  # 2.63e-13/(tgas/10000.0)**0.7
sympy.diff(rec.get_sympy(), "tgas")  # analytic dk/dT, also symbolic
```

A photo-reaction's rate is instead an **unevaluated** `photorates(...)` call. The
parser gives the reaction its `uv` driver from its `_PHOTON` reactant, not by
inspecting the rate — see [reaction categories](#reaction-categories):

```python
net.reactions[0].rate.coefficient  # photorates(1, 13.6, 1000…000.0)
```

The open upper band edge is the float `1e99`; SymPy's `str` prints it in full
as a 100-digit number (abbreviated above), while
[`get_code`](#code-generation) writes it as `1.0e+99`.

<!-- prettier-ignore -->
!!! note "Photo-reactions during code generation"
    Photo reaction rates during code generation are **not kept as photorates** if radiation is enabled. Actual photorates are calculated as a function of photo number/energy density for each radiation band.

### Evaluating rate coefficients and rates

`net.analysis.evaluate(exprs, parameters, densities, functions)` **turns any of the
network's expressions into numbers**: one expression gives a `float` (a rate
coefficient, a rate 𝓡 in cm⁻³ s⁻¹), a sequence a 1-D array (e.g.
`net.reactions.rates()`, in catalogue order), and a matrix an array of its shape
(e.g. an [ODE system](network.md#the-ode-system)'s `rhs` or `jacobian`):

```python
net = Network("networks/demos/water_co.jet")
net.analysis.evaluate(net.reactions[2].rate.coefficient, {"tgas": 100.0})
# 4.382088543149259e-07

parameters = {"tgas": 100.0, "crate": 1.3e-17, "av": 1.0, "chi": 1.0}
net.analysis.evaluate(net.reactions.rate_coefficients(), parameters)[[0, 2, 16]]
# array([1.26100000e-17, 4.38208854e-07, 8.14930913e-12])
net.analysis.evaluate(net.reactions.rates(), parameters, densities={"H": 1e4, ...})
```

- `parameters` gives **a number per symbol name**. Values the expressions do not use
  are ignored.
- `densities` gives **the number density** (cm⁻³) **of each species**, by name or as an
  array in species order; `nden[i]` in an expression reads species *i*.
- `functions` gives **each unknown function** (one the `.jfunc` file calls but does
  not define, such as an interpolated table) a number, an expression of the
  parameters, or a callable without arguments returning either. The function's
  arguments in the network are not used: one value per function.
- With [analysis mode](analysis.md) on, each argument is **merged over the
  matching table** of `net.analysis`, so `net.analysis.evaluate(k)` needs no other
  argument and `net.analysis.evaluate(k, {"tgas": 50.0})` changes only `tgas`.
- A **piecewise** (multi-range) rate **picks its branch** from `tgas`.
- Rates and equations **must be expanded** (`rate.expanded`, `form="expanded"`): a
  `krate[r]` symbol has no value.
- **Missing values** raise one `ValueError` **naming all of them**:
  `Cannot evaluate: no value for parameter av, chi; no density for CO; no value
  for function fshield`.

[`net.visualize`](visualization.md#rate-colouring) uses the same values to
colour its reactions.

### Analysis mode

`net.analysis` holds the values of a network's parameters, species densities
and unknown functions **in one place**, for `evaluate` and the network figures;
see [Analysis mode](analysis.md).

### Attributes

| Attribute             | Type                         | Description                                                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `reactants`           | `Species`                    | Catalogue of reactant species (may repeat, e.g. for 3-body reactions)                                                                                                                                                                                                                                                                                                                                                                      |
| `products`            | `Species`                    | Catalogue of product species                                                                                                                                                                                                                                                                                                                                                                                                               |
| `rate`                | `Rate`                       | Rate per unit volume: `rate.coefficient` (symbolic rate coefficient, units depend on reaction order; read-only: the photo band rate with radiation, else the merged `rate_segments`), `rate.expanded` (`rate.coefficient` × each core reactant's density), `rate.reduced` (the same with `krate[r]`)                                                                                                                                                                                                                       |
| `tmin`                | `float or None`              | Lower temperature bound of rate validity (K); `None` = unbounded                                                                                                                                                                                                                                                                                                                                                                           |
| `tmax`                | `float or None`              | Upper temperature bound of rate validity (K); `None` = unbounded                                                                                                                                                                                                                                                                                                                                                                           |
| `energy`              | `ReactionEnergy`             | The reaction's energy component: `energy.per_event` is the energy one event adds to the gas (erg: the `.jfunc` `deltaE<N>`, else an energy-change plugin, else the file's value, else 0), `energy.change()` its `dE/dt` term |
| `verbatim`            | `str`                        | Human-readable equation `"R1 + R2 -> P1 + P2"`                                                                                                                                                                                                                                                                                                                                                                                             |
| `index`               | `int`                        | File-side source number: file-order row number, **gapped** when rows merge (look one up with `net.reactions.by_source_index(n)`). Not an array subscript                                                                                                                                                                                                                                                                                  |
| `catalogue_index`     | `int`                        | Dense `0..count-1` position inside `net.reactions`; the array subscript used by generated code                                                                                                                                                                                                                                                                                                                                             |
| `serialized`          | `str`                        | Canonical **name-level** identity (isomer-sensitive)                                                                                                                                                                                                                                                                                                                                                                                       |
| `serialized_exploded` | `str`                        | Canonical **atom-level** identity (isomer-insensitive)                                                                                                                                                                                                                                                                                                                                                                                     |
| `categories`          | `ReactionCategories`         | One category per axis concluded by the parser: `collision`, `driver`, `mechanism` (`None` when the source does not say), and their `key` `'1_body|uv|-'` — see [Reaction categories](#reaction-categories) |
| `phases`              | `frozenset[str]`             | Phases of the real species, from their names (`{'gas'}`, `{'gas', 'surf'}` for a freeze-out) — see [Where a reaction happens](#where-a-reaction-happens) |
| `catalysis`           | `ReactionCatalysis`          | Whether a catalyst (`@GRAIN`) takes part: `catalysis.is_catalysed`, `catalysis.catalyst` |
| `photo`               | `PhotoReaction or None` | The photo-reaction component, `None` for non-photo reactions: `config` (the resolved photo settings, same as `rxn.config.photo`), `xsec` (cross sections), `xsec_total` (the spectrum-averaged σ), `custom_rad_rate` (rate from a `.jfunc`, not cross-sections), `bands` (per-band data, each with its radiation `group`), `band_xsecs` (per-band table), `shielding_tables`, and `plot_xsecs()` — see [Photo-reactions](#photo-reactions-a-special-citizen) |
| `config`              | `ReactionConfig`             | The reaction's resolved settings, every key set, e.g. `config.t_cutoff`: behaviour past the outermost temperature bounds, `"clip"`, `"extrapolate"` or `"zero"` (from [`t_cutoff`](../configuration/reference.md#networkreactions)) |
| `rate_segments`       | `RateSegments`               | The per-temperature-range pieces merged into `rate.coefficient` — see [Temperature ranges](#temperature-ranges-and-piecewise-rates)                                                                                                                                                                                                                                                                                                         |
| `rad`                 | `ReactionRadiation`          | The reaction's radiation component: `spectral_yield` (its `.jfunc` `spectralYield`, or `None`) and `group_yields` (per radiation group, or `None`)                                                                                                                                                                                                                                                                                                |
| `species`             | `Species`                    | Unique species on either side (reactants ∪ products), cached                                                                                                                                                                                                                                                                                                                                                                               |
| `elements`            | `Elements`                   | Unique elements across reactants and products, cached                                                                                                                                                                                                                                                                                                                                                                                      |

<!-- prettier-ignore -->
!!! tip "`reactants` and `products` are `Species` Catalogues"
    They are not plain name lists — they are full [`Species`](species.md)
    collections, so **every per-species accessor works on them**
    (`rxn.reactants.names()`, `rxn.products.charges()`, …). The same species may
    appear more than once, so they are built without the length check.

```python
rxn = net.reactions[0]

rxn.verbatim  # 'H + _PHOTON -> H+ + e-'
rxn.reactants.names()  # ['H', '_PHOTON']
rxn.products.names()  # ['H+', 'e-']
rxn.tmin, rxn.tmax  # (None, None)
rxn.index  # 0
```

### Conservation is checked by the network

`Network` checks every reaction for **mass and charge conservation** once the network
is built (`net.check_conservation`): a violation is logged as a warning, or aborts
the load when the network is opened with `strict=True`. A `Reaction` built by hand
**is not checked**; run the checks yourself:

```python
rxn.check_mass()  # True  — mass balances within one electron mass
rxn.check_charge()  # True  — net charge identical on both sides
net.check_conservation(strict=False)  # ConservationReport(mass=(...), charge=(...))
```

`check_mass` deliberately **tolerates a one-electron-mass discrepancy**
(`9.109e-28 g`), so an ionization that "loses" an electron still passes.

---

## Reaction identity: two serialized forms

Just as a [`Specie`](species.md) has a canonical `serialized` identity, so does
a reaction — but a reaction has **two**, and the difference is the whole point.

```python
rxn.serialized  # 'H._PHOTON__H+.e-'    ← name-level  (isomer-sensitive)
rxn.serialized_exploded  # 'H._PHOTON__+/H.e-'   ← atom-level  (isomer-insensitive)
```

Both sort the species on each side, join the species on a side with `.`, and
separate reactants from products with `__`. (The `.` joiner — not `_` — is used
because special pseudo-species names start with `_`.) They differ in _what_ they
sort:

- `serialized` uses species **names**. `HCO+` and `HOC+` are different here.
  This is the form used for `==`, hashing, and the catalogue's serialized
  lookup. Two reactions are equal when their `serialized` strings match.
- `serialized_exploded` uses each species' atom-level `serialized` form, so
  isomers collapse together. This is what `is_isomer_version` compares to decide
  whether two reactions are the same chemistry written with different isomer
  names.

```python
net.reactions[0].is_isomer_version(net.reactions[1])  # False
```

`is_isomer_version` returns `True` only when the atom-level forms match _and_ at
least one species name differs — i.e. **genuine isomer twins**, not identical
reactions.

### Comparing and printing a `Reaction`

A reaction's identity for comparison is its **name-level `serialized` form**.
Equality, ordering, and hashing all reduce to that string — so two reactions
written differently but with the same sorted reactants and products are equal,
regardless of `index`, rate, or temperature bounds:

```python
r0, r1 = net.reactions[0], net.reactions[1]

r0 == r1  # False — different serialized forms
r0 == net.reactions[0]  # True  — same reaction

r0 < r1  # compares serialized strings, not index order
sorted([r1, r0])  # [ReactionObject(H+ + e- -> H), ReactionObject(H + _PHOTON -> H+ + e-)]
```

<!-- prettier-ignore -->
!!! warning "Ordering is by serialized string, not by index"
    `<` / `>` sort on the `serialized` form, which need not match catalogue
    order. Above, `r1` sorts before `r0` even though its `index` is larger.
    Comparing against a non-`Reaction` (e.g. a string) raises `TypeError`.

Because equality is by `serialized`, reactions can be used in `set`s and as
`dict` keys. The duplicate-reaction handling at load time is **stricter** than `==`:
two rows are duplicates only when they share the serialized form, the
[categories](#reaction-categories) _and_ the temperature range (see
[Temperature ranges](#temperature-ranges-and-piecewise-rates)).

Printing a reaction gives its human-readable equation; `repr` wraps it:

```python
str(net.reactions[0])  # 'H + _PHOTON -> H+ + e-'            ← __str__ is the verbatim
repr(net.reactions[0])  # 'ReactionObject(H + _PHOTON -> H+ + e-)'
print(net.reactions[0])  # H + _PHOTON -> H+ + e-
```

`str(reaction)` returning the verbatim equation is what lets you drop a
`Reaction` straight into f-strings and log lines.

---

## Reaction categories

Each reaction carries **one category per axis** in `reaction.categories`,
concluded by the network-format parser as it reads the file. The parser never
inspects the rate expression, so the categories survive custom rates.

- **`collision`**: how many particles meet (`1_body`, `2_body`, `3_body`,
  `many_body`). It is counted from the reactants: electrons and grain species
  count, agents (`_PHOTON`, `_CR`, ...) and catalysts (`@GRAIN`) do not. A parser
  that finds an implied third body (PRIZMO's `ntot` in a rate) makes it `3_body`.
- **`driver`**: what supplies the energy (`thermal`, `uv`, `cosmic_ray`, ...).
- **`mechanism`**: what happens to the species (`dissociative_recombination`,
  `freeze_out`, ...).

**Nothing is guessed.** When the source file does not say, the driver or
mechanism is `None`. The PRIZMO line `H+ + E -> H` names no mechanism, so the
recombination of the running example has neither:

```python
rxn = net.reactions[0]

rxn.categories.collision  # Category('1_body')
rxn.categories.driver  # Category('uv')
rxn.categories.mechanism  # None
rxn.categories.key  # '1_body|uv|-'
net.reactions[1].categories.key  # '2_body|-|-'
```

The **key** joins the three names (`-` for `None`) and is **part of the
reaction's identity**: the same species under another key are another reaction,
such as the thermal and cosmic-ray desorption of `C(surf)` (see
[Ways to find a reaction](#ways-to-find-a-reaction)).

### Category trees

The categories of an axis form **trees**: `uv` is a `photon`,
`dissociative_recombination` a `recombination`, itself an `electron_capture`.
`in` and the filters match a category **or any below it**:

```python
"uv" in rxn.categories  # True
"photon" in rxn.categories  # True  — uv lies below photon
rxn.categories.driver.parent  # Category('photon')
rxn.categories.driver.is_a("photon")  # True
rxn.categories.driver.description  # 'Ultraviolet photon from the external radiation field'
```

Collision categories:

| Category    | Below | Meaning                                                                            |
| ----------- | ----- | ---------------------------------------------------------------------------------- |
| `1_body`    | —     | One particle reacts; photons, cosmic rays and other agents are not counted         |
| `2_body`    | —     | Two particles meet; electrons and grain species count, agent pseudo-species do not |
| `3_body`    | —     | Three particles meet, the third usually carrying away energy                       |
| `many_body` | —     | Four or more particles meet: a net or effective reaction, not one encounter        |

Drivers:

| Category            | Below      | Meaning                                                                                      |
| ------------------- | ---------- | -------------------------------------------------------------------------------------------- |
| `thermal`           | —          | No radiation or energetic particle: thermal motion, or the energy a reaction itself releases |
| `photon`            | —          | Driven by an absorbed photon                                                                 |
| `uv`                | `photon`   | Ultraviolet photon from the external radiation field                                         |
| `x_ray`             | `photon`   | X-ray photon                                                                                 |
| `cosmic_ray_photon` | `photon`   | Ultraviolet photon emitted by H2 excited by cosmic rays inside the cloud                     |
| `particle`          | —          | Driven by the impact of an energetic particle                                                |
| `cosmic_ray`        | `particle` | Direct impact of a cosmic-ray particle                                                       |

Mechanisms:

| Category                        | Below                 | Meaning                                                                  |
| ------------------------------- | --------------------- | ------------------------------------------------------------------------ |
| `ionisation`                    | —                     | A species loses an electron and becomes a cation                         |
| `dissociation`                  | —                     | A species breaks into fragments                                          |
| `detachment`                    | —                     | An anion loses its extra electron                                        |
| `electron_capture`              | —                     | A species captures a free electron (KIDA type 8)                         |
| `recombination`                 | `electron_capture`    | A cation captures an electron                                            |
| `dissociative_recombination`    | `recombination`       | Cation + electron gives neutral fragments                                |
| `radiative_recombination`       | `recombination`       | Cation + electron gives a neutral and a photon                           |
| `electron_attachment`           | `electron_capture`    | A neutral captures an electron and becomes an anion                      |
| `radiative_electron_attachment` | `electron_attachment` | Neutral + electron gives an anion and a photon                           |
| `association`                   | —                     | Two species combine into one product                                     |
| `radiative_association`         | `association`         | Two species combine and emit a photon                                    |
| `associative_detachment`        | `association`         | An anion and a neutral combine and release an electron                   |
| `ion_neutral`                   | —                     | An ion reacts with a neutral                                             |
| `neutral_neutral`               | —                     | Two neutrals react                                                       |
| `charge_exchange`               | —                     | An electron moves from one species to another (KIDA type 5)              |
| `mutual_neutralisation`         | —                     | A cation and an anion neutralise each other                              |
| `collisional_dissociation`      | —                     | A collision breaks a species apart (UMIST CD)                            |
| `grain_charging`                | —                     | Charge moves between a gas species and a grain (KIDA type 0)             |
| `freeze_out`                    | —                     | A gas species sticks to a grain                                          |
| `desorption`                    | —                     | An ice species returns to the gas; the driver says what heats or hits it |
| `chemical_desorption`           | `desorption`          | A surface reaction's energy ejects its product into the gas              |
| `encounter_desorption`          | `desorption`          | A species desorbs on meeting another on an H2-covered surface            |
| `h2_formation_desorption`       | `desorption`          | The energy of H2 forming on the surface ejects a species                 |
| `sputtering`                    | `desorption`          | Cosmic-ray impacts knock ice species into the gas                        |
| `surface_reaction`              | —                     | Species react on or in the ice                                           |
| `langmuir_hinshelwood`          | `surface_reaction`    | Two adsorbed species diffuse, meet and react                             |
| `eley_rideal`                   | `surface_reaction`    | A gas species lands directly on an adsorbed one and reacts               |
| `non_diffusive`                 | `surface_reaction`    | A species reacts as it forms, without diffusing                          |
| `h2_formation`                  | `surface_reaction`    | Two H atoms form H2 on a grain                                           |
| `complex_reaction`              | `surface_reaction`    | Surface reaction with a special rate (Nautilus type 31)                  |
| `transfer`                      | —                     | A species moves between ice layers without reacting                      |
| `surface_swap`                  | `transfer`            | A surface species moves into the bulk ice                                |
| `bulk_swap`                     | `transfer`            | A bulk species moves to the surface                                      |
| `refractory_storage`            | `transfer`            | An ice species is locked into a refractory form (Nautilus type 98)       |
| `excited_species`               | —                     | Reactions of suprathermal (excited) ice species                          |
| `excitation`                    | `excited_species`     | A cosmic ray excites an ice species                                      |
| `relaxation`                    | `excited_species`     | An excited ice species returns to its ground state                       |
| `excited_reaction`              | `excited_species`     | An excited ice species reacts                                            |
| `radiolysis`                    | —                     | A cosmic ray breaks an ice species into fragments                        |

The vocabulary is fixed (`jaff.core.reaction.categories.CATEGORIES`); naming a
category outside it raises `KeyError` with close matches.

### Where each format's categories come from

| Format  | Driver                                          | Mechanism                                 | Details                                                               |
| ------- | ----------------------------------------------- | ----------------------------------------- | --------------------------------------------------------------------- |
| KIDA    | `itype`                                         | `itype`, for some species                 | [KIDA](../designing-networks/formats/kida.md#reaction-categories)     |
| UMIST   | the reaction-type code                          | the reaction-type code                    | [UMIST](../designing-networks/formats/udfa.md#reaction-categories)    |
| UCLCHEM | agent reactant or mechanism keyword             | mechanism keyword                         | [UCLCHEM](../designing-networks/network-formats.md#mechanism-keywords) |
| PRIZMO  | agent reactant, else a word in the rate         | dust reactions only                       | [PRIZMO](../designing-networks/formats/prizmo.md#reaction-categories) |
| KROME   | agent reactant, `# grain` comment, rate words   | recombination on grains, photo-products   | [KROME](../designing-networks/formats/krome.md#reaction-categories) |

An **agent reactant** names the driver in every format: `_PHOTON` gives `uv`,
`_CR` and `_CRP` give `cosmic_ray`, `_CRPHOT` gives `cosmic_ray_photon`.

### Where a reaction happens

Where a reaction happens is **not a category**: it follows from its species.
A species name carries its phase as a tag (`CO(ice)`, `CO(surf)`, `CO(bulk)`;
gas is untagged; see [Species](species.md)). `reaction.phases` is the set of
phases of its real species, and `net.reactions.with_phases(*phases)` keeps the
reactions whose phases all lie among those given (a `ValueError` names an
unknown phase):

```python
uc = Network("uclchem_small_gas")

uc.reactions.with_category("freeze_out")[0].phases  # frozenset({'gas', 'surf'})
len(uc.reactions.with_phases("gas"))  # 379  — gas-phase only
len(uc.reactions.with_phases("gas", "surf", "bulk"))  # 562  — all of them
```

A reaction on a grain that the grain does not take part in, such as H₂ forming
on dust, carries the grain as a **catalyst**: `@GRAIN`, written on the reactant
side only. A catalyst is a special species like `_PHOTON`: kept in the reaction's
identity, left out of the species, rates, ODEs and collision count.

```python
h2 = uc.reactions.catalysed()[0]

h2.verbatim  # 'H + H + @GRAIN -> H2'
h2.catalysis.is_catalysed  # True
h2.catalysis.catalyst  # SpecieObject('@GRAIN')
h2.phases  # frozenset({'gas'})  — the catalyst does not count
```

### Temperature ranges and piecewise rates

A reaction is valid over `[tmin, tmax]`. When the **same** reaction (same species
_and_ same categories) appears in the network file across several **disjoint**
temperature ranges — a common way to fit a rate accurately over a wide
temperature span — JAFF keeps each range as a `RateSegment` and merges them into
a single **piecewise** rate expression on `net.reactions[i].rate.coefficient`:

- each range contributes **its own rate** over that range;
- the gap between two adjacent ranges is bridged by interpolating **linearly in
  $k$** between the two boundary rates;
- behaviour **past the outermost bounds** follows the reaction's
  [`t_cutoff`](../configuration/reference.md#networkreactions) (`clip` holds the boundary
  value; `extrapolate` lets the end segments run on; `zero` makes the rate 0, as
  KROME does). A range covers `Tmin <= T < Tmax`; under `zero` even a single
  constant rate is 0 outside its range.

The individual pieces live on `rxn.rate_segments`; `rxn.tmin` / `rxn.tmax` span
the full merged range. Each piece's `notes` holds what the network file says about
its rate, one mapping per contributing line (empty when the format records nothing;
UMIST files give source type, accuracy and reference, see
[UMIST rate metadata](../designing-networks/formats/udfa.md#rate-metadata)). `rate.coefficient`, `tmin` and `tmax` are derived from the
segments and are **read-only**; change the rates through the segments
(`rxn.rate_segments.map_rates(f)` applies `f` to every piece). A bound of `None` means the range is open on that side
(each format parser maps its "no limit" convention to `None`; see
[Network Formats](../designing-networks/network-formats.md)). The ranges of one
reaction must form a well-ordered sequence:

- only the **lowest** range may be open below (`tmin` is `None`) and only the
  **highest** may be open above (`tmax` is `None`); an open bound anywhere else
  raises a `ValueError`;
- ranges must not **overlap**; overlapping ranges raise a `ValueError` when the
  network is loaded — deduplicate the source network;
- two rows with exactly the **same** range are duplicates rather than separate
  ranges, and are resolved by the network's
  [`duplicate_policy`](../configuration/reference.md#networkreactions) (`preserve-first` by default, with a
  warning; `error` makes it fatal).

<!-- prettier-ignore -->
!!! note "Different categories are different reactions"
    Two file rows with the same species but different categories (e.g. thermal vs
    cosmic-ray desorption) are **not** merged — they are distinct reactions with
    their own rates. Only same-species **and** same-category rows over disjoint
    ranges are stitched into one piecewise rate.

### Photo-reactions, a special citizen

Photo-reactions are to `Reactions` what the electron is to `Species` — present
in the catalogue like any other, but **special-cased throughout**. A photo-reaction
carries a **cross-section table** instead of an analytic rate:

```python
rxn = net.reactions[0]

rxn.rate.coefficient  # photorates(1, 13.6, 1000…000.0)
rxn.photo.xsec  # XsecProps: units, process, database,
#   photon_energy, photo_absorption,
#   photodecay, photodecay_expr, total
len(rxn.photo.xsec.photon_energy)  # number of grid points (energies in eV)
rxn.photo.xsec.photodecay  # cross sections in cm^2 (or None)
rxn.config.photo.pi_database  # the reaction's resolved PI database ("norad", ...)
rxn.config.photo.override_custom_rate  # resolved override_custom_rate
rxn.config.photo.shielding  # resolved shielding table, or None
```

`rxn.photo` holds **what is computed** for the reaction (cross sections, band
data, shielding tables); its settings are `rxn.config`: the global
`[network.reactions]` table with the reaction's own
`[network.reactions.reaction."<serialized>"]` entry applied over it, every key
set.

The `photon_energy` grid is in eV and each process array is in cm² (or `None`
when that process has no data for the reaction). The `process` attribute
carries the boolean `absorption` flag and `decay_type`
(`"ionization"` or `"dissociation"`), identifying the single decay channel held
in `photodecay`. `photo.xsec.database` names the source (`"norad"`,
`"verner"` or `"leiden"`); for Verner, `photon_energy` / `photodecay` are
`None` and the symbolic σ(E) (eV, cm²) is in `photo.xsec.photodecay_expr`.

The catalogue gives you dedicated ways to pick them out:

```python
net.reactions.photo_reactions()  # Vector[Reaction] — just the photo ones
net.reactions.photo_reaction_truths()  # [1, 0]  — 1 where photo
net.reactions.photo_reaction_indices()  # [0]     — their positions
```

When radiation is disabled, a photo-reaction's rate is a `photorates(n, lo, hi)` call,
where `n` is its **1-based position** in `net.reactions.photo_reactions()` and `lo`/`hi`
are the band edges:

```python
net.reactions[0].get_code(lang="cxx")  # 'photorates(1, 13.6, 1.0e+99)'
```

---

## The `Reactions` catalogue

`net.reactions` is **ordered** — the catalogue position (`Reaction.catalogue_index`)
matches the stoichiometry-matrix rows and the generated reaction arrays. Note
this is **not** `Reaction.index`: `index` is the file-side source number, which
is gapped when rows merge (`duplicate_policy` or a temperature-range merge). The
catalogue can be looked up two ways.

### Ways to find a reaction

```python
net.reactions[0]  # by index        → Reaction
net.reactions[-1]  # negative index  → last reaction
net.reactions["H + _PHOTON -> H+ + e-"]  # by verbatim string
net.reactions["H._PHOTON__H+.e-"]  # by serialized form
```

String lookup returns a **single** `Reaction` when the key is unique, and
raises `KeyError` when it is absent. Several reactions can share one serialized
form or verbatim string when they differ only by their
[categories](#reaction-categories) (e.g. thermal vs cosmic-ray desorption); for
such an ambiguous key the lookup returns a `list` of all of them. To get one
reaction, add a category: the lookup succeeds when **exactly one** of them has
that category or one below it.

```python
uc = Network("uclchem_small_gas")

uc.reactions["C(surf)__C"]  # list of 4: cosmic_ray, cosmic_ray_photon, thermal (2)
uc.reactions["C(surf)__C", "cosmic_ray"]  # the cosmic-ray desorption
uc.reactions["C(surf)__C", "h2_formation_desorption"]  # one of the thermal two
uc.reactions["C(surf)__C", "thermal"]  # KeyError: two thermal desorptions
```

The typed helpers:

```python
net.reactions.from_verbatim("H + _PHOTON -> H+ + e-")  # Reaction or None
net.reactions.from_serialized(
    "H._PHOTON__H+.e-"
)  # list[Reaction] (all categories); KeyError if none
net.reactions.all("H._PHOTON__H+.e-")  # Vector[Reaction], [] if none
net.reactions.get(
    "H + _PHOTON -> H+ + e-", category="uv"
)  # Reaction or None; never raises
net.reactions.by_source_index(0)  # by file-side number (Reaction.index), or None
```

`from_serialized` always returns a **list** (every reaction with that serialized
form) and raises `KeyError` when there is none; `all` is the same but yields an
empty `Vector` instead of raising when the key is absent. `get` resolves a
`(serialized, category)` pair and returns `None` rather than raising on a miss or
ambiguity; called without `category`, a key shared by several reactions returns
their `list`, as `net.reactions[key]` does.

### Iteration and count

`net.reactions.count` is the number of reactions, and the catalogue is sized, so
`len(net.reactions)` returns the same value — `count` is the **cached attribute**,
`len()` the **Pythonic spelling**. (The same holds for a single reaction's
`reactants` / `products`, which are `Species` catalogues: `len(rxn.reactants)`
equals `rxn.reactants.count`.)

```python
for rxn in net.reactions:
    print(f"{rxn.index:>3}  {rxn.verbatim:<16}  {rxn.categories.key}")

net.reactions.count  # 2
len(net.reactions)  # 2   — identical
```

### Bulk accessors

Each returns a `Vector` **aligned to catalogue order**.

| Method                  | Returns                 | h_photo result                               |
| ----------------------- | ----------------------- | -------------------------------------------- |
| `verbatim()`            | `Vector[str]`           | `['H + _PHOTON -> H+ + e-', 'H+ + e- -> H']` |
| `categories()`          | `Vector[ReactionCategories]` | keys `1_body\|uv\|-`, `2_body\|-\|-`  |
| `rate_coefficients()`   | `Vector[Basic]`         | the two symbolic rate coefficients           |
| `rates()`               | `Vector[Basic]`         | the two rates (coefficient × densities)      |
| `reactants()`           | `Vector[Species]`       | one `Species` catalogue per reaction         |
| `products()`            | `Vector[Species]`       | one `Species` catalogue per reaction         |
| `tmins()` / `tmaxes()`  | `Vector[float or None]` | `[None, None]` / `[None, None]`              |
| `serialized()`          | `Vector[str]`           | `['H._PHOTON__H+.e-', 'H+.e-__H']`           |
| `serialized_exploded()` | `Vector[str]`           | atom-level serialized strings                |

<!-- prettier-ignore -->
!!! warning "`reactants()` / `products()` return `Species`, not name lists"
    Each element is a full [`Species`](species.md) catalogue, not a list of
    strings. Call `.names()` on it if you want the names.

### Filters

```python
net.reactions.photo_reactions()  # the photo subset (uv driver, a photo component)
net.reactions.with_category("photon")  # uv, x_ray and cosmic_ray_photon reactions
net.reactions.with_category("2_body")  # two-body reactions
net.reactions.with_category("recombination")  # every kind of recombination
net.reactions.with_phases("gas")  # gas-phase reactions
net.reactions.catalysed()  # reactions with a catalyst (@GRAIN)
net.reactions.with_format("prizmo")  # reactions read by the PRIZMO parser
net.reactions.radiation_emitters()  # reactions with a spectralYield<N>
```

`with_category` takes **any name of the vocabulary**, on any axis, and matches it
or a category below it (see [Category trees](#category-trees)); an unknown name
raises `KeyError`. Reactions whose source says nothing on an axis are found by
leaving them out: `[r for r in net.reactions if r.categories.driver is None]`.

---

## `Reaction` methods

### Species membership

`has_reactant` / `has_product` test that **all** given species are on that side;
`has_any_species` tests for **any** on either side. Each accepts a name, a
`Specie`, or a list.

```python
rec = net.reactions[1]  # H+ + e- -> H

rec.has_reactant("H+")  # True
rec.has_reactant(["H+", "e-"])  # True  — all present
rec.has_product("H")  # True
rec.has_any_species("e-")  # True  — on either side
```

### String representations

```python
rxn = net.reactions[0]

rxn.verbatim  # 'H + _PHOTON -> H+ + e-'   (also rxn.get_verbatim())
rxn.get_latex()  # '${\\rm H} + {\\rm \\gamma}\\,\\to\\,{\\rm H^{+}} + {\\rm e^{-}}$'
rxn.serialized  # 'H._PHOTON__H+.e-'
rxn.serialize_exploded()  # 'H._PHOTON__+/H.e-'
```

### Code generation

`get_code` renders the rate expression as **source for a target language**. Supported
keys: `python`, `c`, `cxx`, `fortran`, `rust`, `julia`, `r`.

```python
rec = net.reactions[1]

rec.get_code(lang="python")  # '2.63e-13*(tgas/10000.0)**(-0.7)'
rec.get_code(
    lang="cxx"
)  # '2.6299999999999999e-13*std::pow(tgas/10000.0, -0.69999999999999996)'
rec.get_code(lang="fortran")  # '2.63d-13*(tgas/10000.0d0)**(-0.7d0)'
rec.get_code(lang="julia")  # '2.63e-13 * (tgas / 10000.0) .^ (-0.7)'
```

`get_flux_expression` builds the reaction flux `k[i] * y[idx_R1] * y[idx_R2]…`
from each reactant's `fidx`, with **configurable variable names and brackets**:

```python
rec.get_flux_expression(idx=1)
# 'k[1] * y[idx_hj] * y[idx_e]'

rec.get_flux_expression(idx=1, rate_variable="k", species_variable="nden", brackets="()")
# 'k(1) * nden(idx_hj) * nden(idx_e)'
```

### Plotting

`Reaction.plot_rate_coefficient` and `rxn.photo.plot_xsecs` forward to the
[`jaff.plotting`](../../reference/plotting/index.md) functions `plot_rates` and
`plot_xsecs`. They return `(fig, axes)` (a 2-D array of axes), so plots can be
**edited further or saved**. The figure is closed in pyplot once it has been
saved / shown (`fig.savefig(...)` still works); pass `close=False` to keep it
open.

```python
rec.plot_rate_coefficient()  # κ vs temperature (log–log), one curve

photo = net.reactions.photo_reactions()[0].photo
photo.plot_xsecs()  # all processes, eV vs Mb
photo.plot_xsecs(processes="photodecay")  # one process only
photo.plot_xsecs(energy_unit="nm", xsec_unit="cm^2")  # wavelength + cm² axes
photo.plot_xsecs(bands=True)  # band-averaged bars
photo.plot_xsecs(save="h_xsec.pdf", show=False)  # write to disk
```

`plot_rate_coefficient` spans `[tmin, tmax]`, defaulting to `2.73 K` and `1e6 K`
when a bound is `None`. `plot_xsecs` returns `None` for non-photo reactions
(those with `photo` or `photo.xsec` set to `None`) or when no requested process has data.
`plot_rate_coefficient` returns `None` for photo reactions, whose rate carries a
symbolic radiation-density variable that cannot be evaluated against
temperature.

#### Comparing several reactions

Pass a list to the free functions (or call the `Reactions` catalogue methods).
Without `grid` everything **shares one axes**; with `grid` each top-level item is
**a panel** and a nested list is overlaid on one panel:

```python
from jaff.plotting import plot_rates, plot_xsecs

big = Network("uclchem_small_gas")  # h_photo has only two reactions
r = list(big.reactions.with_category("thermal"))
plot_rates(r[:5])  # five curves, one axes
plot_rates([r[0], [r[1], r[2]]], grid=(1, 2))  # two panels
plot_rates(r[:12], grid=(3, 4))  # one panel per reaction (12 cells)
plot_rates(r[:30])  # auto grid (1, 3): 12 + 12 + 6 curves

photo = [p for p in big.reactions.photo_reactions() if p.photo.xsec]
plot_xsecs(photo[:4], grid=(2, 2), bands=True)
```

Without `grid`, more curves than the style's `legend_max` (default 12) are
split in order over an **automatic grid** so every legend stays readable; raise the
cap with `style={"legend_max": 20}` or pass an explicit `grid`. The split
panels get one legend group each in the right margin (`legend="axes"`, headed
`(a)`, `(b)`, …); otherwise one shared legend keys the whole figure, in a free
bottom-right grid cell or the right margin. Panels sit on a tight grid with
y tick labels and panel titles inside (`"paper"` style); axis labels common to
every panel are drawn once for the whole figure. Rates that cannot be
evaluated against temperature are skipped with one summary warning.

```python
net.reactions.plot_rates(legend="axes", save="catalogue.pdf")  # whole catalogue
```

Curves are **coloured first**, then given new line styles once the colours run
out. See the [`jaff.plotting`](../../reference/plotting/index.md) reference for the
figure-spec format, themes and legends.

---

## Common patterns

### Conservation audit

```python
report = net.check_conservation(strict=False)

if report.ok:
    print("All reactions conserve mass and charge.")
else:
    print(f"Mass not conserved: {report.mass}")
    print(f"Charge not conserved: {report.charge}")
```

### Formation and destruction pathways

```python
def pathways(net, species_name):
    formed = [r for r in net.reactions if r.has_product(species_name)]
    destroyed = [r for r in net.reactions if r.has_reactant(species_name)]
    print(f"{species_name}: {len(formed)} formation / {len(destroyed)} destruction")
    for r in formed:
        print(f"  +  {r.verbatim}")
    for r in destroyed:
        print(f"  -  {r.verbatim}")


pathways(net, "H+")
```

### Group reactions by category

```python
from collections import Counter

Counter(c.key for c in net.reactions.categories())
# Counter({'1_body|uv|-': 1, '2_body|-|-': 1})
Counter(str(c.driver) for c in net.reactions.categories())
# Counter({'uv': 1, 'None': 1})
```

### Export to CSV

```python
import csv

with open("reactions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["index", "reaction", "categories", "tmin", "tmax", "n_reactants", "n_products"]
    )
    for rxn in net.reactions:
        w.writerow(
            [
                rxn.index,
                rxn.verbatim,
                rxn.categories.key,
                rxn.tmin,
                rxn.tmax,
                len(rxn.reactants),
                len(rxn.products),
            ]
        )
```
