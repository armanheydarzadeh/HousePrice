# HousePrice
# House Price Prediction

A simple Python project that models the relationship between the number of rooms and house price using nonlinear (exponential) regression.

## Model

price = a · e^(b · rooms)

The parameters `a` and `b` are estimated with `scipy.optimize.curve_fit`.

## Tech Stack

- Python
- NumPy
- SciPy
- Matplotlib

## Usage

```bash
git clone https://github.com/armanheydarzadeh/HousePrice.git
cd HousePrice
pip install numpy scipy matplotlib
python main.py
```

## Limitations

Room count alone is a weak predictor, as prices vary widely for the same number of rooms.

## Future Work

- Add features such as area, location and building age
- Handle outliers
- Compare with other regression models

## Author

Arman Heydarzadeh — [GitHub](https://github.com/armanheydarzadeh)
