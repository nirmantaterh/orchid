"""Fresh SQL rules of the kinds the learner missed in the final test (computed amounts, ordering by amount, thresholds).
Development set for the "more candidates" gate: NOT part of task_kinds.PROJECTS, so the finished final test is unchanged."""
from task_kinds import R

DEV = {
    "bonxie": R("sql", "Report amounts in thousands: amount divided by 1000, as a decimal.", amount_expr="amount / 1000.0"),
    "coua": R("sql", "Report amounts in whole dollars: cents divided by 100, rounded to a whole number.",
              amount_expr="ROUND(amount / 100.0)"),
    "drongo": R("sql", "List items A to Z, and the biggest amount first within one item.", order="item ASC, amount DESC"),
    "elaenia": R("sql", "Leave out small sales: rows with amount under 20000 never count.", where=["amount >= 20000"]),
    "fody": R("sql", "Leave out deleted rows and test rows: neither is a real sale.", where=["deleted_at IS NULL", "is_test = 0"]),
    "gerygone": R("sql", "List regions A to Z, and newest first within one region.", order="region ASC, sold_on DESC"),
}
