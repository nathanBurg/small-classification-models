# Attribution: digits.u8

`digits.u8` is the scikit-learn `load_digits()` dataset (1,797 8×8 grayscale images of
handwritten digits, pixel values 0–16) stored as raw bytes, one byte per pixel, in C order.
It is used only by SCM's tests (`linear_svm_train` and `kernel_svm_train`) as a reference
training set.

The scikit-learn copy comes from the UCI Machine Learning Repository's *Optical Recognition
of Handwritten Digits* dataset.

- Creators: E. Alpaydin and C. Kaynak
- Source: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
- License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

Citation:

> Alpaydin, E. & Kaynak, C. (1998). *Optical Recognition of Handwritten Digits* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50P49

Changes: the data was converted from the scikit-learn array to raw bytes. No values were changed.
