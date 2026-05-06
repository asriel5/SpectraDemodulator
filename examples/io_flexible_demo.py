from pathlib import Path

from spectra_demodulator import load_dataset_flexible, read_spectra_flexible, save_spectra_labels_csv


def main():
    root = Path(__file__).resolve().parents[2]
    data_root = root / "Data" / "dataExa"

    # Example 1: Read OVA file with headers/metadata
    ova_path = data_root / "OVA-1.txt"
    res = read_spectra_flexible(
        str(ova_path),
        wavelength_column="X Axis - Wavelength (nm)",
        header_mode="infer",
    )
    print("OVA spectra shape:", res["spectra"].shape)

    # Example 2: Dataset loader with flexible IO
    spectra, labels, meta, missing, mismatched = load_dataset_flexible(
        spectra_root=str(data_root),
        label_file=None,
        reader_params={
            "header_mode": "infer",
            "orientation": "row",
        },
        on_mismatch="warn_skip",
    )
    print("dataset spectra shape:", spectra.shape)
    print("mismatched files:", len(mismatched))

    # Save outputs
    out_dir = root / "SpectraDemodulator" / "examples" / "io_out"
    save_spectra_labels_csv(
        spectra,
        labels,
        spectra_csv=str(out_dir / "spectra.csv"),
        labels_csv=str(out_dir / "labels.csv"),
    )


if __name__ == "__main__":
    main()
