# Changelog

All notable changes to this project are documented here. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2027-01-01

### Breaking

- Submitting work asynchronously on the WebGPU device now returns an optional submission handle because the underlying graphics queue may return none.
- Waiting for a specific WebGPU submission now accepts an optional submission handle to match.

### Changed

- Updated runtime dependencies including dataframe processing, Python bindings, GPU compute, quantile estimation, and numerical libraries.

### Fixed

- Handled missing quantile estimates gracefully when computing bin boundaries and scaling features.
- Updated WebGPU device creation and buffer mapping to match the current graphics library release.

## [0.1.2] - 2026-11-06

### Changed

- `0.1.1`: its tag was never published, and this release carries its changes. Use 0.1.2.
- `PyMonotonicConstraint`, `PyFeatureType`: lose `Copy`. A Rust caller clones them.

## [0.1.1] - 2026-11-06

### Changed

- `README`, crate description: state what the crate does.
