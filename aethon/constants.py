"""Physical constants and solver parameters that never change between runs."""

SEC_PER_YEAR = 365.25 * 24 * 3600
KELVIN_OFFSET = 273.15

H_SEARCH_MAX = 2000.0  # [W/(m²·K)]
T_SEARCH_MAX_YEARS = 1000.0
MIN_H_MARGIN_C = 1.0

DEFAULT_RTOL = 1e-3
