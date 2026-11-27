# scikit-link

<picture>
  <source srcset="docs/content/public/brand/atlas-latente.svg">
  <img src="https://raw.githubusercontent.com/rodrigo-arenas/scikit-link/main/docs/content/public/brand/atlas-latente.svg" width="400" alt="Atlas latente: a sample traced through related tables into a learned neighborhood.">
</picture>

Relational machine learning in Python. A scikit-learn-compatible library for
machine learning on multi-table relational data.

> [!NOTE]
> scikit-link is in early development. There is no release yet: the package
> layout, tooling and documentation site are in place and the first estimators
> are being built.

## What it is for

Real data usually lives in several tables linked by keys: customers, their orders
and the products in those orders. scikit-link is designed to learn from those
tables directly, with estimators that follow the scikit-learn API and work inside
pipelines, cross-validation and hyperparameter search.

- The population table `X` has one row per sample; the related tables are passed
  to the estimator as a database object.
- Features come from the type and values of your columns. Dates are optional.
- What is learned during `fit` comes only from rows reachable from the training
  samples.

## Installation

scikit-link requires Python 3.12 or later. Until the first release, install the
development version from the repository:

```bash
pip install "scikit-link @ git+https://github.com/rodrigo-arenas/scikit-link"
```

Check the installation:

```python
import sklink

sklink.show_versions()
```

## Documentation

- Website: <https://scikit-link.rodrigo-arenas.com/>
- Development docs: <https://scikit-link.rodrigo-arenas.com/dev/>

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, the checks and
the testing policy. Security reports follow [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
