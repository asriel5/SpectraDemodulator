def crop_spectra(spectra, start_idx, end_idx):
    """
    Slice spectra by index range [start_idx, end_idx).
    """
    return spectra[:, start_idx:end_idx]
