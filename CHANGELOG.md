# Changelog

## 1.0.0 — 2026-11-12

- Freeze the initial `ClauseOpt` API and publish package version 1.0.0.
- Validate Nesterov configuration and reject invalid per-parameter-group algorithm names.
- Reject boolean values for `matrix_steps`.
- Add regression tests for sparse gradients, invalid group overrides, untouched parameters without gradients, and configuration validation.
- Fix CI test discovery by making `benchmarks` an explicit Python package.
- Document installation, configuration, validation commands, and known limitations.

This release does not claim a quality or speed advantage over AdamW or Muon.
