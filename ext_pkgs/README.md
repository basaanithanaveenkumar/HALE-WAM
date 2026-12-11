# ext_pkgs

Third-party sources as git submodules. `robocasa` is for reference only; `Hale-NeuralLens` is a tool you can run.

| directory | upstream | used for |
|---|---|---|
| `robocasa` | robocasa/robocasa | kitchen manipulation simulator |
| `Hale-NeuralLens` | basaanithanaveenkumar/Hale-NeuralLens | turns a PyTorch model into an interactive architecture diagram linked to its code (MIT) |

```bash
git submodule update --init --depth 1 ext_pkgs/robocasa
git submodule update --init --depth 1 ext_pkgs/Hale-NeuralLens
```

Draw HALE-WAM with NeuralLens (needs the submodule and torch; see its README for the Rust viewer):

```bash
uv pip install -e 'ext_pkgs/Hale-NeuralLens[torch]'
cd ext_pkgs/Hale-NeuralLens && neurallens show examples/halewam_out/graph.json --view code
```
