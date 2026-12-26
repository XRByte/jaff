---
tags:
    - User-guide
    - Network
---

# Network Formats

JAFF can currently parse five file formats that are standard in the astrochemical modelling community. Format detection is **automatic** — JAFF inspects the file content and picks the correct parser without requiring a format flag.

<!-- prettier-ignore -->
!!! tip "You never declare the format"
    Detection is **per line**, not per file. JAFF classifies each reaction line on its
    own, so a single file can mix formats freely (see [Using these formats in
    JAFF](#using-these-formats-in-jaff)). The file extension is **ignored**.

## Supported Formats

| Format      | Origin                                     | Paper                                                               |
| ----------- | ------------------------------------------ | ------------------------------------------------------------------- |
| [**KIDA**](formats/kida.md) | Kinetic Database for Astrochemistry | [A&A 689, A63 (2024)](https://doi.org/10.1051/0004-6361/202450606)  |
| [**UDFA**](formats/udfa.md) | UMIST Database for Astrochemistry (Rate22) | [A&A 682, A109 (2024)](https://doi.org/10.1051/0004-6361/202346908) |
| [**PRIZMO**](formats/prizmo.md) | Protoplanetary disk photochemistry code | [MNRAS 494, 4471 (2020)](https://doi.org/10.1093/mnras/staa971)     |
| **KROME**   | Astrophysical chemistry & microphysics lib | [MNRAS 439, 2386 (2014)](https://doi.org/10.1093/mnras/stu114)      |
| **UCLCHEM** | Gas-grain astrochemical Python code        | [AJ 154, 38 (2017)](https://doi.org/10.3847/1538-3881/aa773f)       |

---

## Rate Expression Variables

All rate expressions are parsed as SymPy expressions. The following physical symbols are **canonical across all formats** (they are the fixed symbols of `NetworkSymbols`):

| Symbol  | Description                                      | Units         |
| ------- | ------------------------------------------------ | ------------- |
| `tgas`  | Gas temperature                                  | K             |
| `tdust` | Dust grain temperature                           | K             |
| `av`    | Visual extinction                                | magnitudes    |
| `crate` | Primary cosmic-ray ionisation rate per H nucleus | s⁻¹           |
| `chi`   | Radiation field strength (Draine 1978 units)     | dimensionless |
| `chi_pe`| Local field scaled to the photoelectric band (6–13.6 eV), from self-consistent radiation transport + dust. See [Photochemistry](photochemistry.md#self-consistent-photoelectric-field-chi_pe) | dimensionless |
| `Zd`    | Dust-to-gas ratio relative to the Milky Way      | dimensionless |
| `vdisp` | Velocity dispersion                              | cm s⁻¹        |
| `ph_E`  | Photon energy (variable of cross sections and spectral profiles) | eV |

The following convenience symbols are **replaced by density expressions** after loading (names are matched case-insensitively):

| Symbol             | Replaced by                                                          |
| ------------------ | -------------------------------------------------------------------- |
| `ntot`             | Total number density (sum of all species densities), cm⁻³            |
| `n_<species>`      | That species' number density, e.g. `n_H2`, `n_e`; charges are written `j` (+) and `k` (−), e.g. `n_Hj` for H⁺ |
| `n_<element>_nuc`  | Nucleus number density of an element, e.g. `n_H_nuc`, cm⁻³          |
| `rc_<N>`           | Rate coefficient of reaction number `<N>` in the network file (see [Auxiliary Functions](auxiliary-functions.md)) |

Any other symbol (for example a dust-to-gas ratio `d2g`) is left as a **free variable** that you supply at run time.

Format-specific shorthand variables (e.g. `t32`, `te`, `invtgas` from KROME files) are **automatically rewritten** to the canonical symbols above during parsing.

---

## KIDA Format

KIDA networks (e.g. kida.uva.2024) are **fixed-width tables** whose rate law comes from
the reaction type and formula columns. They have their own page:
[KIDA Format](formats/kida.md) (columns, rate laws, temperature ranges, and how JAFF
is checked against Nautilus, the code kida.uva.2024 was released with).

---

## UDFA Format

UMIST rate files (e.g. Rate22) are **colon-delimited lines**, one reaction per line with
all its temperature ranges. They have their own page: [UDFA Format](formats/udfa.md)
(columns, rate laws, temperature ranges, sums of fits, and how JAFF is checked against
the codes that read these files).

---

## PRIZMO Format

PRIZMO networks are **Fortran-flavoured text files**: `reactants -> products [tmin, tmax]
rate` lines whose rates are Fortran expressions, an optional `VARIABLES{}` block, and
blocks for PRIZMO's own code generator. They have their own page:
[PRIZMO Format](formats/prizmo.md) (reaction lines, comments and `&` continuation,
variables, photo and dust reactions, the blocks JAFF ignores, and where JAFF differs
from PRIZMO).

---

## KROME Format

KROME networks are **comma-separated reaction lines** whose columns are set by an
`@format:` header, with Fortran rate expressions and `@var:` aliases. They have their
own page: [KROME Format](formats/krome.md) (columns, species names and suffixes,
densities in rates, reaction categories, reactions on grains, conditional rates and
built-in shortcuts).

---

## UCLCHEM Format

**Source:** [uclchem.github.io](https://uclchem.github.io/)

UCLCHEM networks are **comma-separated**, produced by the UCLCHEM Python tool. Every reaction always carries three reactant and four product slots; empty slots are filled with the `NAN` sentinel (this `NAN` is what **identifies the format**). Gas-phase species have no prefix; ice-surface species are prefixed with `#`, bulk-ice species with `@`.

### Column layout

```text
R1,R2,R3,P1,P2,P3,P4,α,β,γ,Tmin,Tmax,reduced_mass,extrapolate
```

| Field          | Description                                            |
| -------------- | ------------------------------------------------------ |
| `R1–R3`        | Reactants; unused slots are `NAN`                      |
| `P1–P4`        | Products; unused slots are `NAN`                       |
| `α β γ`        | Arrhenius parameters                                   |
| `Tmin Tmax`    | Valid temperature range (K)                            |
| `reduced_mass` | Reduced mass of the reactants                          |
| `extrapolate`  | `True`/`False` — in UCLCHEM, allow rate use outside `[Tmin, Tmax]` |

UCLCHEM switches a rate off only when the gas temperature falls outside
`[Tmin, Tmax]`, and gives the reactions it generates itself (freeze-out,
desorption, ice swaps, …) the placeholder range `0`–`10000` K. A `Tmin` of zero or
below therefore never applies, and JAFF treats it as **no lower bound** (`None`).

<!-- prettier-ignore -->
!!! warning "`extrapolate` is currently not honoured"
    Due to a known parser issue the flag is **never read** as `True`: every row keeps
    its own `[Tmin, Tmax]` whatever its `extrapolate` value. The `reduced_mass`
    column is not used either.

### Example

A comprehensive example can be found at `networks/uclchem_small_gas/uclchem_small_gas_network.jet`

```text
!
! Small gas network from UCLCHEM v3.5.1
! Species notation: @ = bulk ice, # = surface ice, no prefix = gas phase
!

H,CRP,NAN,H+,E-,NAN,NAN,5.98e-18,0.0,0.0,10.0,41000.0,0.0,False
C,PHOTON,NAN,C+,E-,NAN,NAN,3.5e-10,0.0,3.76,10.0,41000.0,0.0,False
C,CO+,NAN,CO,C+,NAN,NAN,1.1e-10,0.0,0.0,10.0,41000.0,0.0,False
@C,BULKSWAP,NAN,#C,NAN,NAN,NAN,1.0,0.0,0.0,0.0,10000.0,0.0,False
```

### Mechanism keywords

UCLCHEM encodes the reaction *mechanism* **as a keyword in a reactant slot**
(`CRP`, `CRPHOT`, `PHOTON`, `FREEZE`, `THERM`, `DESCR`, `DEUVCR`, `DESOH2`,
`LH`, `LHDES`, `ER`, `ERDES`, `H2FORM`, `BULKSWAP`, `SURFSWAP`). JAFF reads this
keyword to (a) set the reaction
[categories](../working-with-networks/reactions.md#reaction-categories) and (b) select
the rate-coefficient formula. The radiation and cosmic-ray keywords
`CRP`, `CRPHOT` and `PHOTON` are kept as the pseudo-species `_CRP`, `_CRPHOT` and
`_PHOTON` (e.g. `H,CRP,…` becomes `H + _CRP -> H+ + e-`); the grain-mechanism
keywords (`FREEZE`, `THERM`, `LH`, `BULKSWAP`, …) are **dropped** from the species
list. Reactions with no keyword are two-body gas-phase reactions using the
Kooij/Arrhenius form.

The keyword gives the **driver and mechanism**:

| Keyword    | Driver              | Mechanism                 |
| ---------- | ------------------- | ------------------------- |
| `PHOTON`   | `uv`                | —                         |
| `CRP`      | `cosmic_ray`        | —                         |
| `CRPHOT`   | `cosmic_ray_photon` | —                         |
| `FREEZE`   | `thermal`           | `freeze_out`              |
| `THERM`    | `thermal`           | `desorption`              |
| `DESCR`    | `cosmic_ray`        | `desorption`              |
| `DEUVCR`   | `cosmic_ray_photon` | `desorption`              |
| `DESOH2`   | `thermal`           | `h2_formation_desorption` |
| `LH`       | `thermal`           | `langmuir_hinshelwood`    |
| `LHDES`    | `thermal`           | `langmuir_hinshelwood`    |
| `ER`       | `thermal`           | `eley_rideal`             |
| `ERDES`    | `thermal`           | `eley_rideal`             |
| `H2FORM`   | `thermal`           | `h2_formation`            |
| `BULKSWAP` | `thermal`           | `bulk_swap`               |
| `SURFSWAP` | `thermal`           | `surface_swap`            |
| none       | `thermal`           | —                         |

`LHDES` and `ERDES` share the mechanism of `LH` and `ER`: they differ by their
product, which leaves the ice (its name has no `(surf)` tag). `H2FORM` reactions
(`H + H -> H2` on grains) get the **`@GRAIN` catalyst**. Where a reaction happens
follows from its species: `#X` is read as `X(surf)` and `@X` as `X(bulk)` (see
[Where a reaction happens](../working-with-networks/reactions.md#where-a-reaction-happens)).

Not every mechanism has a closed-form, per-line rate. The gas-phase and grain
non-thermal mechanisms (`CRP`, `CRPHOT`, `PHOTON`, `FREEZE`, `DESCR`, `DEUVCR`,
two-body) are emitted as rate expressions; the surface-diffusion and
bulk/surface-swap mechanisms (`THERM`, `DESOH2`, `LH`, `LHDES`, `ER`, `ERDES`,
`H2FORM`, `BULKSWAP`, `SURFSWAP`) **need machinery JAFF does not yet expose** (dust
temperature, a surface competition formula, or coupling to another reaction's
rate) and are emitted as `0.0`. The full per-mechanism formula table, source
references, and the free symbols each rate expects are documented in the parser's
`README.md` (`src/jaff/core/parsers/network/_formats/uclchem/`).

!!! note "Multiple temperature ranges"
    When the same reaction (same species **and** mechanism) is listed over
    several disjoint `[Tmin, Tmax]` ranges, JAFF merges the rows into one
    reaction with a piecewise rate — see
    [Temperature ranges and piecewise rates](../working-with-networks/reactions.md#temperature-ranges-and-piecewise-rates).
    **Overlapping ranges** raise a `ValueError`; the same reaction repeated over the
    exact same range is a duplicate, resolved by the
    [duplicate policy](../configuration/reference.md#networkreactions).

---

## Using these formats in JAFF

Since these formats are simple text files, JAFF can read any of these formats **irrespective of the file name extension**. However, it is recommended to use the `.jet` extension for JAFF networks for the sole purpose of consistency. Network formats in JAFF can also be **combined in a single file** and JAFF will be able to correctly detect and parse that format.

### How a line's format is recognised

Each line is checked on its own, **in this order**:

1. **PRIZMO**: the reaction arrow `->` and the `[tmin, tmax]` bracket, before any comma.
2. **UDFA**: the line starts with its index and a colon (`326:CE:...`).
3. **KROME**: any other line with a comma (a `,NAN` field makes it UCLCHEM instead).
4. **UCLCHEM**, then **KIDA** (fixed-width columns).

So a KROME rate may contain `:` (e.g. `get_Hnuclei(n(:))`) and a KROME comment may
contain `->` without the line being taken for UDFA or PRIZMO. A line no format
recognises but that has `->` or `:` is reported as an invalid PRIZMO or UDFA
reaction (e.g. a PRIZMO line missing its `[tmin, tmax]`), **not skipped**.

### Example

An example of combined reaction formats can be found at `networks/demos/demo1.jet`

```text
VARIABLES{
    invt = 1d0 / Tgas
    t32 = Tgas / 3d2
}

H+ + E -> H                    [0, 300]   3.61e-12*t32**(-0.75)

# KIDA format
N2         CR                     N          N                                             5.000e+00  0.000e+00  0.000e+00 1.25e+00 0.00e+00 logn  1  -9999   9999  1     1 1  1

# UMIST format
326:CE:CO:N2+:N2:CO+:::1:7.40e-11:0.00:0.0:10:41000:M:A:"10.1063/1.438893"::

# KROME format (default)
16,H2,E,,H,H,E,,NONE,NONE,5.6e-11*exp(-102124e0*invT)*Tgas**0.5

# KROME format (custom)
@format:R,R,P,P,rate
N2+,E,N,N,1.7e-7*(Tgas/3e2)**(-0.3)
```
