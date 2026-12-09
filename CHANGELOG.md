# CHANGELOG

<!-- version list -->

## v0.0.0 (2026-12-09)

- Initial Release

## v0.10.1 (2026-10-12)

### Bug Fixes

- **ci**: Resume nightly mutation tests across runs
  ([#4](https://github.com/amela16/mthesis/pull/4),
  [`fbb01e6`](https://github.com/amela16/mthesis/commit/fbb01e6a13389e40906eb7cf15403f280941cf18))


## v0.10.0 (2026-10-10)

### Bug Fixes

- **ci**: Pin python to 3.14 ([#3](https://github.com/amela16/mthesis/pull/3),
  [`748d540`](https://github.com/amela16/mthesis/commit/748d5407da7a96f02679edc5088fded78c305b67))

### Documentation

- Regenerate api docs
  ([`30ddb82`](https://github.com/amela16/mthesis/commit/30ddb822a8353302198366998eaa07a4626460e6))

### Features

- Check MLPs for the Clever Hans effect ([#3](https://github.com/amela16/mthesis/pull/3),
  [`748d540`](https://github.com/amela16/mthesis/commit/748d5407da7a96f02679edc5088fded78c305b67))


## v0.9.0 (2026-10-09)

### Documentation

- Regenerate api docs
  ([`de58562`](https://github.com/amela16/mthesis/commit/de585620090d5be2e7c97c253f6f39273aece7db))

### Features

- Expand {pair} in models_from
  ([`7c2f143`](https://github.com/amela16/mthesis/commit/7c2f143f6a527702b51dd3fadaed1ed9977c399f))


## v0.8.0 (2026-10-09)

### Documentation

- Regenerate api docs
  ([`d8b4be2`](https://github.com/amela16/mthesis/commit/d8b4be2f9143a62d5a37f2fdd97dffdb2fff6916))

### Features

- Reuse trained MLPs from another run folder via models_from
  ([`6423a94`](https://github.com/amela16/mthesis/commit/6423a942ebb1ae38b8d16793c42d50bc0bb4210a))


## v0.7.0 (2026-10-08)

### Features

- Heatmap cosine similarities for LRP heatmaps
  ([`3b3fee1`](https://github.com/amela16/mthesis/commit/3b3fee1b39fd80cf889666a0f705574168c3cb70))


## v0.6.0 (2026-10-08)

### Features

- Select the LRP heatmap cut layer via CUT_LAYER
  ([`e5476a4`](https://github.com/amela16/mthesis/commit/e5476a4c6df838a9000c1f43bed09af8369b3c55))


## v0.5.0 (2026-10-08)

### Build System

- Add zennit for LRP explanations ([#2](https://github.com/amela16/mthesis/pull/2),
  [`94e399e`](https://github.com/amela16/mthesis/commit/94e399ee7d751ad369393ac1cfdae2bd7234cb01))

### Continuous Integration

- Allow starting the nightly mutation tests manually
  ([`fdc6c55`](https://github.com/amela16/mthesis/commit/fdc6c55cb76c07f86967577235119554b8025dc0))

- Make nightly mutation testing run ([#2](https://github.com/amela16/mthesis/pull/2),
  [`94e399e`](https://github.com/amela16/mthesis/commit/94e399ee7d751ad369393ac1cfdae2bd7234cb01))

### Documentation

- Regenerate API reference for LRP modules ([#2](https://github.com/amela16/mthesis/pull/2),
  [`94e399e`](https://github.com/amela16/mthesis/commit/94e399ee7d751ad369393ac1cfdae2bd7234cb01))

### Features

- LRP heatmaps for ResNet explanations ([#2](https://github.com/amela16/mthesis/pull/2),
  [`94e399e`](https://github.com/amela16/mthesis/commit/94e399ee7d751ad369393ac1cfdae2bd7234cb01))

### Refactoring

- Rename package src to mthesis ([#2](https://github.com/amela16/mthesis/pull/2),
  [`94e399e`](https://github.com/amela16/mthesis/commit/94e399ee7d751ad369393ac1cfdae2bd7234cb01))

### Breaking Changes

- Modules move from src.* to mthesis.*; run stages as python -m mthesis.run.<stage> instead of
  python -m src.run.<stage>.


## v0.4.0 (2026-10-04)

### Features

- Per-image agreement of native and transferred MLP classifiers
  ([`fbf7c28`](https://github.com/amela16/mthesis/commit/fbf7c2807726d2ef9cbc426874ae16c9fc2bb846))


## v0.3.0 (2026-10-04)

### Features

- Heatmap cosine similarities for SHAP heatmaps
  ([`132e1e9`](https://github.com/amela16/mthesis/commit/132e1e9f2abab1890d0b7a7f373aa4e32290690d))


## v0.2.1 (2026-10-04)

### Bug Fixes

- Exclude failing cluster node head023
  ([`a173ad7`](https://github.com/amela16/mthesis/commit/a173ad7f9fe32f4c869a84d23502735e787180f1))

### Build System

- Add apptainer image recipe and complete its dependencies
  ([`3e2240e`](https://github.com/amela16/mthesis/commit/3e2240e2991944ffb14d048f51fe20d08b86e400))

- Install container dependencies from pyproject.toml
  ([`a1cd626`](https://github.com/amela16/mthesis/commit/a1cd62665fe6bda98847426cbf0631395f5c7d48))

- Use the container built in this repo in all slurm scripts
  ([`f303305`](https://github.com/amela16/mthesis/commit/f30330586e392cf474216642f98b845c07f76c63))


## v0.2.0 (2026-10-04)

### Continuous Integration

- Drop api docs hook from pre-commit and tolerate test script imports
  ([`fbca1ea`](https://github.com/amela16/mthesis/commit/fbca1eacd68172bb62d1daf7b4677525d356f8ac))

### Documentation

- Add api new documentation
  ([`e17a424`](https://github.com/amela16/mthesis/commit/e17a424e13eefd27a38600283187c01ba10ebc4c))

### Features

- Gradient SHAP heatmaps for ResNet explanations
  ([`fac22c0`](https://github.com/amela16/mthesis/commit/fac22c05d1043931a2492d8082750e470cdd40a4))


## v0.1.0 (2026-10-04)

- Initial Release
