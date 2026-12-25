# Neural networks

Labs for the Neural networks course (2011–2012). Each `cvicenieN` ("exercise N") directory is independent.

Most of the code is based on *Machine Learning: An Algorithmic Perspective* by Stephen Marsland.

| Directory | Topic | Run |
|---|---|---|
| `cvicenie1` | Perceptron, linear regression | `logic.py`, `linreg_logic_eg.py`, `pcn.py`, `pima.py`, `auto-mpg.py` |
| `cvicenie2` | Linear models: image restoration with general inverse (GI) and correlation matrix memory (CMM). The script only shows the images; uncomment the calls in `main()` to restore them | `linear_models.py` |
| `cvicenie3` | Multi-layer perceptron | `logic.py`, `iris.py`, `sinewave.py` |
| `cvicenie4` | Principal component analysis | `pcademo.py` |
| `cvicenie5` | Self-organising map | `somdemo.py`, `moredemos.py` |
| `cvicenie6` | Radial basis functions, least squares, perceptron | `iris.py`, `least_squares.py`, `pcn.py` |

## Usage

Requires Python 3, NumPy and Matplotlib.

```sh
pip install numpy matplotlib
cd cvicenie3        # scripts load data relative to their own directory
python iris.py
```

Most scripts use random weights, data or splits, so their results differ between runs.

## License

Mixed, see [LICENSE](LICENSE). Files based on Marsland's code are for **non-commercial use only**.
