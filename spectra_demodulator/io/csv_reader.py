import pandas as pd


def read_spectra_data(filepath, has_params=True, as_numpy=False, dtype="float32"):
    """
    Read CSV and return spectra data and optional parameters.
    """
    df = pd.read_csv(filepath, header=None, dtype=dtype)

    if has_params:
        spectra_data = df.iloc[:, :-1]
        params_data = df.iloc[:, -1]
        if as_numpy:
            return spectra_data.to_numpy(), params_data.to_numpy()
        return spectra_data, params_data

    if as_numpy:
        return df.to_numpy()
    return df


def save_processed_data(filepath, data):
    """
    Save processed data to CSV.
    """
    data.to_csv(filepath, index=False)
