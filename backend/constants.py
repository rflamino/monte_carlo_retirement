MONTHS_PER_YEAR: int = 12
DEFAULT_PLOT_FILENAME: str = "retirement_projection.png"
SMALL_EPSILON: float = 1e-6

# Largest accepted RNG seed. numpy's legacy RandomState -- used for the
# trajectory sample-path draw -- rejects anything above this.
MAX_SEED: int = 2**32 - 1

# Plotting constants
TEXT_INPUT_COLOR = "#1f77b4"
TEXT_OUTPUT_COLOR = "#ff7f0e"
