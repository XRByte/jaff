---
tags:
    - User-guide
    - Network
---

# UDFA Format

**Source:** [The UMIST Database for Astrochemistry](https://umistdatabase.uk/).
**Reference:** Millar et al. [2024, A&A 682, A109](https://doi.org/10.1051/0004-6361/202346908)
(Rate22, bundled as `networks/rate22_final`).

The UMIST Database for Astrochemistry (UDFA) publishes its rate files and the paper
that defines them, **no code**. JAFF reads a rate file as the paper describes it, and
is checked against two codes that read the same files: the UMIST converter of
[KROME-X](https://github.com/alupi24/krome-x) (`umist2krome`) and the reaction reader
of [UCLCHEM](https://github.com/uclchem/UCLCHEM) (`makerates`).

## Column layout

A rate file is **colon-delimited**: a leading integer ID and a reaction-type code, then
up to two reactants and four products, with unused slots left empty between
consecutive colons.

```text
ID:type:R1:R2:P1:P2:P3:P4:NTR:α:β:γ:Tmin:Tmax:<extra>...[:α:β:γ:Tmin:Tmax:<extra>...]
```

| Field       | Description                                                         |
| ----------- | ------------------------------------------------------------------- |
| `ID`        | Integer reaction index                                              |
| `type`      | Reaction class code (e.g. `AD`, `IN`, `RA`, `DR`, `CP`, `CR`, `PH`) |
| `R1–R2`     | Reactants (empty if fewer than 2)                                   |
| `P1–P4`     | Products (empty if fewer than 4)                                    |
| `NTR`       | Number of temperature ranges (parameter blocks) that follow         |
| `α β γ`     | Arrhenius parameters of one block                                   |
| `Tmin Tmax` | Valid temperature range (K) of one block                            |
| `<extra>`   | Per-block metadata: source type, accuracy, reference, notes (see [Rate metadata](#rate-metadata)) |

Each of the `NTR` parameter blocks becomes one temperature segment of the reaction, so
a reaction with several ranges is **written on a single line**. All blocks must have the
same number of fields; double-quoted metadata may contain `:`.

```text
1:AD:C-:C:C2:e-:::1:5.00e-10:0.00:0.0:10:41000:L:C:"10.1086/190665":"Prasad and Huntress 1980":
2:AD:C-:CH2:C2H2:e-:::1:5.00e-10:0.00:0.0:10:41000:L:C:"10.1086/190665":"Prasad and Huntress 1980":
3:AD:C-:CH:C2H:e-:::1:5.00e-10:0.00:0.0:10:41000:L:C:"10.1086/190665":"Prasad and Huntress 1980":
```

In these lines the `1` after the products is `NTR`.

## Rate coefficients

The rate expression depends on `type`:

| Type          | Rate coefficient                          |
| ------------- | ----------------------------------------- |
| `CP`          | `α/ζ₀ · crate`                            |
| `CR`          | `α γ/(1−ω) (tgas/300)^β / ζ₀ · crate`     |
| `PH`          | `α · chi · exp(−γ · av)`                  |
| anything else | `α (tgas/300)^β exp(−γ/tgas)` (Kooij)     |

- **Cosmic-ray ionisation** (`CP`) and **cosmic-ray-induced photoreactions** (`CR`) are
  tabulated for `ζ₀ = 1.36×10⁻¹⁷ s⁻¹` and scale with `crate / ζ₀`; `ω = 0.5` is the grain
  albedo of the database's own models.
- **Photoreactions** (`PH`) are tabulated for the unshielded interstellar field
  (eq. 3), so `α` is scaled by **the field strength `chi`** (Draine units; `chi = 1` is
  the database's field), as the KIDA and UCLCHEM parsers do. `chi` is a runtime
  parameter of the network. With radiation enabled, a photoreaction's rate comes from
  the spectrum and its cross sections instead, and `chi` is not used.
  **No self-shielding is applied** to the tabulated rate: `exp(−γ av)` is dust
  extinction only, so H₂ and CO photodissociation run unshielded. Shielding acts on
  the band rates, so it needs radiation enabled (see
  [Shielding](../photochemistry.md#shielding)).

**The numbers are kept as written**: `α`, `β` and `γ` go into the rate exactly as the
file gives them, and the `CP` / `CR` prefactors are computed from them at full
precision. A temperature factor whose parameter is zero is left out.

## Rate metadata

After its bounds, each block says **where its rate comes from** (Millar et al. 2024,
sect. 2). JAFF keeps it on the block's rate segment, as `notes`:

| Field     | Key           | Values                                                                                        |
| --------- | ------------- | --------------------------------------------------------------------------------------------- |
| entry 15  | `source_type` | `M` measured, `C` calculated, `E` estimated, `L` literature                                  |
| entry 16  | `accuracy`    | `A` <25 %, `B` <50 %, `C` within a factor of 2, `D` within an order of magnitude, `E` highly uncertain (McElroy et al. 2013, Table 1) |
| entry 17  | `reference`   | DOI or URL of the data source                                                                 |
| entry 18  | `note`        | free text, e.g. `Prasad and Huntress 1980`, `Millar i-d`                                      |

Values are kept as written, quotes removed; an empty field is left out, and four
lines' stray `! comment` after the last field joins the `note`.

```python
net.reactions[0].rate_segments[0].notes
# ({'source_type': 'L', 'accuracy': 'C', 'reference': '10.1086/190665',
#   'note': 'Prasad and Huntress 1980'},)
```

`notes` holds **one mapping per line** behind the rate: a sum of fits (see
[Sums of fits](#sums-of-fits)) keeps both lines' entries, and a duplicate dropped by
`duplicate_policy` takes its entry with it.

## Reaction categories

The `type` code gives each reaction its **driver** and **mechanism** categories
(Millar et al. 2024, Table 1); the collision category is counted from the reactants.

| Code  | Driver              | Mechanism                       |
| ----- | ------------------- | ------------------------------- |
| `AD`  | `thermal`           | `associative_detachment`        |
| `CD`  | `thermal`           | `collisional_dissociation`      |
| `CE`  | `thermal`           | `charge_exchange`               |
| `CP`  | `cosmic_ray`        | —                               |
| `CR`  | `cosmic_ray_photon` | —                               |
| `DR`  | `thermal`           | `dissociative_recombination`    |
| `IN`  | `thermal`           | `ion_neutral`                   |
| `MN`  | `thermal`           | `mutual_neutralisation`         |
| `NN`  | `thermal`           | `neutral_neutral`               |
| `PH`  | `uv`                | —                               |
| `RA`  | `thermal`           | `radiative_association`         |
| `REA` | `thermal`           | `radiative_electron_attachment` |
| `RR`  | `thermal`           | `radiative_recombination`       |

**An unknown code says nothing**: driver and mechanism are left unset.

## Temperature ranges

A `Tmin` of zero or below means **no lower bound**, and a `Tmax` of `41000` K or above
(UMIST's upper limit) means **no upper bound**; both become `None`. Outside a range the
rate follows the [`t_cutoff`](../../configuration/reference.md) setting. The paper
leaves extrapolation to the user ("it is unlikely that any one prescription works for
all reactions"), and the codes differ: KROME-X and UCLCHEM give zero outside a range by
default.

**A rate measured at one temperature has no bounds.** 28 Rate22 lines give a
range with `Tmin = Tmax`, the temperature of the measurement, e.g. line 5522
(`H2CCCH+ + C6H6`, `1.40E-09:-0.5:0.0:300:300`). JAFF reads such a line with no
bounds: its formula applies **at every temperature**, as UCLCHEM reads a reaction
listed once, and `t_cutoff` does not apply. 25 of them are constants; three carry
a temperature dependence, which then extrapolates from the measured temperature:

| Line       | Reaction                              | Measured at | Rate coefficient                   |
| ---------- | ------------------------------------- | ----------- | ---------------------------------- |
| 5522       | `H2CCCH+ + C6H6 -> C5H5CCH2+ + C2H2`  | 300 K       | `1.40e-9 (T/300)^-0.5`             |
| 7694, 7695 | `OH + H2SiO -> HSiO + H2O`, `-> SiOH + H2O` | 873 K | `6.25e-12 exp(-85.4/T)`         |

Kept as a range, `Tmin <= T < Tmax` would hold at no temperature: under
`t_cutoff = "zero"` these reactions would vanish, and under `"clip"` the rate
would be frozen at its measured value.

**A gap between two ranges of one line is interpolated**, as the paper recommends, so
the rate has no jump.

**A range repeated on one line counts once.** UMIST 7244 (`CH4 + CN`) and 7246
(`CH4 + OH`) give the same range with the same parameters twice; JAFF keeps one copy
and warns, as KROME-X does.

## Sums of fits

Some rate coefficients are **a sum of Kooij fits over the same temperature range**,
one fit per line (Millar et al. 2024, sect. 2.2): their lines must be added. Every other
reaction listed twice over the same range is a duplicate, resolved by
`duplicate_policy` (default `preserve-first`, keeping the first line). Set the policy
to `"sum"` **for the summed reactions only**, in the `jaff.toml` next to the network,
keyed by each reaction's serialized form:

```toml
[network.reactions.reaction."O.Si__SiO._PHOTON"]
duplicate_policy = "sum"
```

A global `duplicate_policy = "sum"` would also add genuine duplicates. The bundled
Rate22 network ships this `jaff.toml` for its eight sums of fits
([`rate22_final`](../predefined-networks.md#rate22_final)).

## Checked against the reference codes

| Point                      | Paper                         | KROME-X                | UCLCHEM                   | JAFF                       |
| -------------------------- | ----------------------------- | ---------------------- | ------------------------- | -------------------------- |
| `CP`, `CR` formulas        | eqs. 2 and 4, `ζ₀`, `ω = 0.5` | same                   | same                      | same                       |
| `PH` field factor          | rates for the standard field  | `uv_scale` parameter   | `radfield / 1.7`          | `chi` (Draine units)       |
| Parameters                 | —                             | exact                  | exact                     | exact                      |
| Several ranges on one line | piecewise                     | piecewise              | first range only          | piecewise                  |
| Gap between ranges         | interpolate                   | closed by the lower    | —                         | interpolated               |
| Repeated range on a line   | —                             | kept once              | —                         | kept once, warned          |
| Sums of fits               | added                         | added                  | added                     | added where configured     |
| Outside a range            | no prescription               | zero below the range   | zero, unless unique       | `t_cutoff` (default clip)  |
| `Tmin = Tmax`              | no prescription               | zero below `Tmin`      | formula everywhere        | formula everywhere         |
