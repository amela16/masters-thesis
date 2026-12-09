import pandas as pd

from mthesis.utils.paths import get_git_root

VISION_MODEL = (
    "resnet50_robustness"  # "resnet34_robustness" | "resnet50_robustness" | "resnet18"
)
WATERMARK_SCALES = [0.3, 0.6, 0.9, 1.2]

INPUT_DIR = (
    get_git_root()
    / "ckpts"
    / "resnet"
    / "test"
    / "watermark_scale_sweep"
    / VISION_MODEL
)
OUTPUT_DIR = INPUT_DIR / "diff"

MODEL_KEYS = ("source", "target")
VARIANT_KEYS = ("clean", "watermark")


def load_confusion_matrix(matrix_name: str, tag: str) -> pd.DataFrame:
    path = INPUT_DIR / f"{matrix_name}_confusion_matrix{tag}.csv"
    dataframe = pd.read_csv(path, index_col=0)
    dataframe.index = [name.removeprefix("true:") for name in dataframe.index]
    dataframe.columns = [name.removeprefix("pred:") for name in dataframe.columns]
    return dataframe


def diff_confusionmatrix() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prediction_shift_rows = []

    for scale in WATERMARK_SCALES:
        tag = f"_scale{scale:.2f}"
        print(f"\n=== watermark scale {scale} ===")

        matrices = {
            f"{model_key}_{variant_key}": load_confusion_matrix(
                f"{model_key}_{variant_key}", tag
            )
            for model_key in MODEL_KEYS
            for variant_key in VARIANT_KEYS
        }

        for model_key in MODEL_KEYS:
            clean_matrix = matrices[f"{model_key}_clean"]
            watermark_matrix = matrices[f"{model_key}_watermark"]

            number_of_images = int(clean_matrix.to_numpy().sum())
            print(f"{model_key} model, number of images: {number_of_images}")

            # full difference confusion matrix
            delta = watermark_matrix - clean_matrix
            delta.to_csv(OUTPUT_DIR / f"delta_confusion_matrix_{model_key}{tag}.csv")
            print(f"Delta confusion matrix ({model_key} model, watermark - clean):")
            print(delta.to_string())

            # prediction-frequency change for every class
            for class_name in clean_matrix.columns:
                n_clean = int(clean_matrix[class_name].sum())  # type: ignore
                n_watermark = int(watermark_matrix[class_name].sum())  # type: ignore

                p_clean = n_clean / number_of_images
                p_watermark = n_watermark / number_of_images

                prediction_shift_rows.append(
                    {
                        "scale": scale,
                        "model": model_key,
                        "class": class_name,
                        "delta_p": p_watermark - p_clean,
                    }
                )

    prediction_shift_df = pd.DataFrame(prediction_shift_rows)
    prediction_shift_df.to_csv(OUTPUT_DIR / "class_prediction_shift.csv", index=False)
    print("\nPer-class prediction-frequency shift (clean vs. watermark):")
    print(prediction_shift_df.to_string(index=False))

    # --- Summary tables per model: rows = class, columns = scale, entries = delta_p ---
    for model_key in MODEL_KEYS:
        model_shift_df = prediction_shift_df[prediction_shift_df["model"] == model_key]
        summary_df = model_shift_df.pivot(
            index="class", columns="scale", values="delta_p"
        )
        summary_df.columns = [f"{scale:.2f} scale" for scale in summary_df.columns]
        summary_df.to_csv(OUTPUT_DIR / f"class_delta_p_by_scale_{model_key}.csv")
        print(f"\nDelta p by scale ({model_key} model):")
        print(summary_df.to_string())

    print(f"\nResults saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    diff_confusionmatrix()
