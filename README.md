# EnMAP-Box plugin – install dependencies without admin rights

Installs the Python packages required by the [EnMAP-Box](https://enmap-box.readthedocs.io/) QGIS plugin
**without administrator rights**, also when QGIS is installed under `C:\Program Files`.

The packages are installed with `pip --target` into the active QGIS user profile
(`<profile>/python/dependencies/<python version>`, the folder also used by the QPIP plugin).
A small managed block in QGIS's `startup.py` adds this folder at the end of the Python path at
every QGIS start, so packages that QGIS ships itself keep priority. No plugin code is changed.
Running the script again updates an existing block.

| Script | Installs |
|---|---|
| `install_qgis_dependencies_base.py` | EnMAP-Box **base** only: colorama, defusedxml, netCDF4, pyqtgraph, scikit-image, scikit-learn, skops (no deep learning). Small and easy to audit. |
| `install_qgis_dependencies.py` | Presets `enmap-box-base`, `enmap-box-full-cpu`, `enmap-box-full-cuda` (adds torch, torchvision, lightning, segmentation-models-pytorch, …), or any `--packages` / `--requirements` list. |

numpy and GDAL come with QGIS: pip is constrained to QGIS's numpy major version, and numpy
copies pulled in by pip are removed again so QGIS's own numpy stays in use.

## Usage

Run the script with the Python that runs QGIS.

**QGIS Python console** (*Plugins → Python Console*), adjust the path:

```python
script=r"C:/Users/you/Downloads/install_qgis_dependencies_base.py"; exec(open(script,encoding="utf-8").read()); main([])
```

```python
script=r"C:/Users/you/Downloads/install_qgis_dependencies.py"; exec(open(script,encoding="utf-8").read()); main(["--plugin","enmap-box-full-cpu"])
```

**OSGeo4W Shell** (Windows), `python-qgis-ltr.bat` or a terminal, as a normal user:

```bat
python install_qgis_dependencies_base.py
python install_qgis_dependencies.py --plugin enmap-box-full-cuda
```

Restart QGIS afterwards. Useful options: `--profile NAME`, `--dry-run`, `--no-startup`;
see the docstring at the top of each script for all options.

## Uninstall

Delete `<profile>/python/dependencies/<python version>` and the block between
`# >>> qgis-universal-deps (managed) >>>` and `# <<< qgis-universal-deps (managed) <<<`
in `startup.py` in the QGIS settings folder (Windows: `%APPDATA%\QGIS\QGIS3\startup.py`).

## License

[GNU General Public License v3.0](LICENSE) – © HAWK Forest Monitoring Lab (Hans Fuchs)
