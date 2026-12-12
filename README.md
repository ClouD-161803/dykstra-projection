# Dykstra Projection

Research code for the paper *Analysis of Dykstra's Algorithm for Polyhedra using Dynamical Systems Reformulation* by Riki Demma, Claudio Vestini, and Idris Kempf, with the preprint [arXiv:2511.18132](https://doi.org/10.48550/arXiv.2511.18132). It is not a library.

```bash
uv sync --group benchmark                      # setup
make -C C                                      # build the C solvers
.venv/bin/python -m unittest discover -s tests # tests
.venv/bin/python -m dykstra.paper_figures      # figures
```
