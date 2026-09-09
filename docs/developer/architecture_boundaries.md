# Architecture boundaries

TensorAtlas separates mathematical declarations, symbolic normalization, and concrete representations so that symbolic reasoning does not depend on coordinates, matrices, or numerical backends.

Canonical implementation layers are:

- `tensoratlas.semantics` for component-free mathematical declarations and expression structure.
- `tensoratlas.normalization` for canonicalization, identity reduction, and symbolic simplification.
- `tensoratlas.realizations` for coordinates, frames, components, matrices, and numerical workflows.
- `tensoratlas.pipeline` for orchestration across those layers.

The curated user-facing surface is `tensoratlas.api`. Internal implementation modules depend on canonical layers directly rather than importing through the public API.

## Compatibility imports

Deprecated import paths are listed in `compatibility_manifest.json`. A deprecated compatibility module must be a pure facade: it may import, re-export, define `__all__`, and emit a deprecation warning, but it must not contain mathematical algorithms or stateful registries.

Subsystem ownership and canonical module locations are listed in `subsystem_ownership.json`. A subsystem may retain a compatibility implementation only when the ownership file identifies that path as canonical or transitional; deprecated paths must be pure shims.

## Core package

`tensoratlas.core` uses PEP 562 lazy attribute resolution. Importing the package does not initialize component/frame or vector-calculus implementations. Component and vector-calculus names resolve directly to:

- `tensoratlas.realizations.components`
- `tensoratlas.realizations.vector_calculus`

Direct imports from `tensoratlas.core.components` and `tensoratlas.core.vector_calculus` are deprecated compatibility imports.

## Coordinate charts

A chart declaration that does not contain metric components is represented by `tensoratlas.semantics.charts.ChartSpec`. Coordinate metrics, Christoffel symbols, curvature calculations, geodesics, parallel transport, and the chart catalog live in `tensoratlas.realizations.coordinate_charts`.

`tensoratlas.charts` is a public facade over the realization module for application code that uses the established chart API.

## Tensor algebra ownership

Algebraic normalization of explicit radicals and algebraic numbers lives in `tensoratlas.normalization.algebraic`. The old `tensoratlas.basic_algebraic_reduce` module is a compatibility facade.

Abstract and indexed tensor declarations are exposed through `tensoratlas.semantics.abstract_tensors` and `tensoratlas.semantics.indexed_tensors`. Their normalization entry points are exposed through `tensoratlas.normalization.abstract_tensors`, `tensoratlas.normalization.indexed_tensors`, and `tensoratlas.normalization.tensor_reduction`. Array/component operations are exposed through `tensoratlas.realizations.tensor_arrays`.
