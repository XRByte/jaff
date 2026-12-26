---
tags:
    - User-guide
    - Network
---

# KROME Format

**Source:** [kromepackage.org](https://kromepackage.org/).
**Reference:** Grassi et al. [2014, MNRAS 439, 2386](https://doi.org/10.1093/mnras/stu114).

KROME files are **comma-separated reaction lines** whose column semantics are set by an optional `@format:` header. Global Fortran-style variable aliases can be defined with `@var:`. Other KROME declaratives (e.g. `@common:`, `@noTabNext`) are ignored. Comment lines start with `#` or `!`, and a reaction line may end with a `#` or `!` comment (see [Reactions on grains](#reactions-on-grains) for comments that mention grains).

## `@format:` header

```text
@format:idx,R,R,R,P,P,P,P,tmin,tmax,rate
```

Tokens: `idx` (index), `R` (reactant), `P` (product), `tmin`/`tmax` (temperature bounds, K), `rate` (reaction rate coefficient). Tokens are case-insensitive. A header applies to **every following reaction line** until the next header; lines before any header use the default layout shown above (`idx,R,R,R,P,P,P,P,tmin,tmax,rate`). Each line must have exactly as many reactant and product slots as the active layout declares; empty slots are left blank between commas.

Temperature bounds may be written `NONE` (no limit) and may carry **Fortran comparison prefixes** such as `.LE.` or `>`, which are stripped. Fortran double-precision literals (`1d4`) are accepted in bounds and rates.

## Species names

`E` / `e` is the electron (`e-`); `g` / `G` is the photon (`_PHOTON`); `CR`, `CRP`,
`CRPHOT` and `PHOTON` become `_CR`, `_CRP`, `_CRPHOT` and `_PHOTON`; `HE` is written
`He`. A photon carries no density, so it does not change the rate equations; it sets
the reaction's [categories](#reaction-categories).

KROME and krome-x qualify a species with a **suffix**, in any case and before or after
the charge. JAFF writes the spin as a prefix and the phase as a tag (see the
[name grammar](../../working-with-networks/species.md#the-name-grammar)):

| KROME                         | JAFF       |
| ----------------------------- | ---------- |
| `H2_ortho`, `H2_para`, `H2_meta` | `o-H2`, `p-H2`, `m-H2` |
| `CO_dust`, `CO_ice`           | `CO(ice)`  |
| `CO_surface`                  | `CO(surf)` |
| `CO_bulk`                     | `CO(bulk)` |

<!-- prettier-ignore -->
!!! warning "Not yet supported"
    krome-x's `_total`, `_grain` and chemisorbed `_c_dust` suffixes have no JAFF form
    yet: a species written with one fails to parse.

## Densities in rates

KROME reads a species density in a rate as `n(idx_X)` (or `n_global(idx_X)`), where
`X` is KROME's identifier of the species (`Cj` for `C+`). JAFF reads it as the
`n_X` shorthand (`n(idx_Cj)` becomes `n_Cj`, the density of `C+`; see
[Referencing species densities](../auxiliary-functions.md#referencing-species-densities)).
A species with a prefix or a phase tag is written `n("o-H2")`, `n("CO(ice)")`.

## Reaction categories

A KROME line names no mechanism, so JAFF reads the
[categories](../../working-with-networks/reactions.md#reaction-categories) from what
the line holds, first match wins:

1. **A grain comment** (see [Reactions on grains](#reactions-on-grains)): driver
   `thermal`, mechanism `recombination` for a cation + `e-`, else none.
2. **An agent reactant**: `_PHOTON` gives `uv`, `_CR` and `_CRP` give `cosmic_ray`,
   `_CRPHOT` gives `cosmic_ray_photon`.
3. **A photon product**: driver `thermal`; mechanism `radiative_recombination` for
   a cation + `e-` (`H+,E,,H,g`), `radiative_electron_attachment` for a neutral +
   `e-`, `radiative_association` without an electron (`H,H+,,H2+,g`).
4. **Three or more real reactants**: nothing more is said.
5. **The rate**: `photo` gives `uv`, `crate` (`user_crate`, `user_crflux`) gives
   `cosmic_ray`, the whole word `av` (`user_Av`) gives `uv`.

Otherwise driver and mechanism are left unset. A rate with `ntot` (the total
density) has an **implied third body**: the collision category is `3_body`. A rate
containing `photo` without a photon among the reactants gets the `_PHOTON` reactant,
and a rate of `auto` is a photo rate whose value comes from the cross sections.

## Reactions on grains

KROME itself ignores comments, but a comment mentioning `grain` or `grains` marks a
**reaction on grains**: JAFF adds the `@GRAIN` catalyst to its reactants (see
[Where a reaction happens](../../working-with-networks/reactions.md#where-a-reaction-happens)).
The comment wins over the rate: a grain recombination whose rate depends on `av`
through the grain charge is no photo reaction.

```text
223,H,H,H2,3d-18*sqrt(Tgas)*fA # H2 formation on grains
```

reads as `H + H + @GRAIN -> H2`.

## Conditional rates

A rate may start with a Fortran condition, `if(<condition>): <rate>`; the rate then
**applies only while the condition holds** and is 0 otherwise:

```text
24,HE+,g,,HE++,E,,,NONE,NONE,if(user_Trad.gt.1d3): 5.0d1*user_Trad**(1.63d0)
```

becomes `Piecewise((50*user_trad**1.63, user_trad > 1000), (0, True))`. The condition
may compare with `.gt.`, `.ge.`, `.lt.`, `.le.` (or `>`, `>=`, `<`, `<=`) and combine
comparisons with `.and.` / `.or.`; `.eq.`, `.ne.` and `.not.` are **not supported yet**. A
row's `tmin`/`tmax` still apply on top of the condition.

## Built-in temperature shortcuts

As in KROME, a rate may use these names **without defining them** (names are
case-insensitive; `Tgas` is the gas temperature in K):

| Name | Value | Name | Value |
| --- | --- | --- | --- |
| `logT` | `log10(Tgas)` | `sqrTgas` | `sqrt(Tgas)` |
| `lnT` | `ln(Tgas)` | `invsqrT` | `1 / sqrt(Tgas)` |
| `Te` | `Tgas * 8.617343e-5` (eV) | `sqrT32` | `sqrt(T32)` |
| `lnTe` | `ln(Te)` | `invsqrT32` | `1 / sqrt(T32)` |
| `T32`, `t3` | `Tgas / 300` | `Tgas2`, `Tgas3`, `Tgas4` | `Tgas**2`, `Tgas**3`, `Tgas**4` |
| `t4` | `Tgas / 1e4` | `T0` | `288` (K) |
| `invT`, `invTgas` | `1 / Tgas` | `T02`, `T03`, `T04` | `T0**2`, `T0**3`, `T0**4` |
| `invT32` | `1 / T32` | `T0inv` | `1 / T0` |
| `invTe` | `1 / Te` | | |

An `@var` of the same name **replaces the built-in value**.

## Variable aliases

```text
@var:te      = tgas * 8.617343e-5
@var:invtgas = 1e0 / tgas
@var:t32     = tgas / 3e2
```

<!-- prettier-ignore -->
!!! warning "No inline comments on `@var` lines"
    A trailing comment such as `@var:x = tgas / 3e2   ! note` makes the expression
    **unparseable**: the variable is skipped with a warning and `x` is left as a free
    symbol in every rate that uses it. Put comments on their own line.

## Example

A comprehensive example can be found at `networks/COthin/react_COthin.jet`

```text
#rates for CO network similar to Glover+2010
@var:Hnuclei = get_Hnuclei(n(:))
@common: user_crate,user_Av,user_Tdust

@var: Te = Tgas*8.617343d-5
@var: invT = 1d0/Tgas

@format:idx,R,R,R,P,P,P,Tmin,Tmax,rate
9,He,H+,,He+,H,,NONE,1d4,1.26d-9*Tgas**(-.75)*exp(-127500d0*invT)
10,He,H+,,He+,H,,1d4,NONE,4d-37*Tgas**4.74
```

The two lines cover adjacent temperature ranges of the same reaction, so JAFF merges
them into **one reaction with a piecewise rate**.
