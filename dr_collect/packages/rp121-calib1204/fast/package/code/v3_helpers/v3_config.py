"""Shared v3 alignment configuration (owned by dr; read by sampled_plan/physics).

Single source of truth for the SKU whitelist, per-bottle grasp height bands
(Piper 70 mm jaw), physics DR ranges and gripper gates. Never relax values here
without a spec change.
"""

SCHEMA = "rp-ras-v3-config/1"

# --- SKU whitelist ---------------------------------------------------------
APPROVED_SKUS = (0, 1, 8, 12, 16)
EXCLUDED_SKUS = (7, 14)            # 7 茉莉蜜茶, 14 脉动: body exceeds 70 mm jaw
SKU_NAMES = {0: "王老吉", 1: "统一阿萨姆", 8: "雀巢丝滑拿铁", 12: "康师傅绿茶", 16: "雪碧"}
SKU_HEIGHT_MM = {0: 250.3, 1: 250.3, 8: 182.6, 12: 250.4, 16: 251.1}

BASKET_KINDS = ("shallow",)
BOTTLES_PER_BASKET = {"shallow": (2, 3)}
# Both 2-bottle and 3-bottle episodes use the shallow basket (deep basket cancelled).
SKUS_BY_BASKET = {"shallow": (0, 1, 8, 12, 16)}
SKU_WHITELIST = APPROVED_SKUS
DEEP_BASKET_SKUS = ()

# GRASP_HEIGHT_MM[sku][basket_kind] = (lo_mm, hi_mm), inclusive, measured from
# the collision bottom of the bottle along its axis.
GRASP_HEIGHT_MM = {
    0:  {"shallow": (125, 135)},
    1:  {"shallow": (120, 130)},
    8:  {"shallow": (105, 115)},
    12: {"shallow": (125, 130)},
    16: {"shallow": (125, 135)},
}
GRASP_HEIGHT_STEP_MM = 5

# --- physics DR --------------------------------------------------------------
MASS_SCALE_RANGE = {"default": (0.85, 1.15), 12: (0.80, 0.92)}
STATIC_FRICTION_RANGE = (0.95, 1.32)
DYNAMIC_FRICTION_RANGE = (0.85, 1.20)

# --- gripper gates -----------------------------------------------------------
GRIPPER_OPEN_TARGET_M = 0.070
NON_INTERACTION_MIN_WIDTH_M = 0.0695
CONTACT_FORCE_THRESH_N = 0.04


def basket_kind_for(count: int) -> str:
    if count in (2, 3):
        return "shallow"
    raise ValueError(f"v3 supports 2 or 3 bottles, got {count}")


def check_sku(sku: int, basket_kind: str) -> None:
    sku = int(sku)
    if sku in EXCLUDED_SKUS or sku not in APPROVED_SKUS:
        raise ValueError(f"SKU {sku} is excluded by the v3 whitelist {APPROVED_SKUS}")
    if sku not in SKUS_BY_BASKET[basket_kind]:
        raise ValueError(f"SKU {sku} is not allowed in the {basket_kind} basket {SKUS_BY_BASKET[basket_kind]}")


def grasp_height_range_mm(sku: int, basket_kind: str):
    check_sku(sku, basket_kind)
    band = GRASP_HEIGHT_MM[int(sku)].get(basket_kind)
    if band is None:
        raise ValueError(f"SKU {sku} has no grasp band for {basket_kind}")
    return band


def grasp_height_choices_mm(sku: int, basket_kind: str):
    lo, hi = grasp_height_range_mm(sku, basket_kind)
    return list(range(int(lo), int(hi) + 1, GRASP_HEIGHT_STEP_MM))


def check_grasp_height(sku: int, basket_kind: str, h_mm: float) -> None:
    lo, hi = grasp_height_range_mm(sku, basket_kind)
    if not (lo - 1e-6 <= float(h_mm) <= hi + 1e-6):
        raise ValueError(f"SKU {sku} grasp height {h_mm} mm outside {basket_kind} band [{lo}, {hi}]")


def mass_scale_range(sku: int):
    return MASS_SCALE_RANGE.get(int(sku), MASS_SCALE_RANGE["default"])
