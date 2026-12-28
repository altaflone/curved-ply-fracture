"""Comparison of an accepted history with the linear cohesive law, Eq. (23)."""


def compare_with_linear_law(rows, strength, toughness, *, field=None, area=1.0):
    """Peak stress, and deviations of opening and crack energy from 1 - sigma / s on the softening branch.

    The states between 0.9 and 0.1 of the strength and the last one are compared. `field` is None for a bar.
    """
    stress_key = "traction" if field is None else "material_stress"
    energy_key = "crack_energy" if field is None else f"crack_energy_{field}"
    stresses = [float(row[stress_key]) / strength for row in rows]
    peak = max(range(len(rows)), key=stresses.__getitem__)
    selected = [i for i in range(peak + 1, len(rows) - 1) if 0.1 <= stresses[i] <= 0.9] + [len(rows) - 1]
    critical = 2 * toughness / strength
    states = []
    for i in selected:
        target = 1 - stresses[i]
        opening = float(rows[i]["separation"]) / critical
        energy = float(rows[i][energy_key]) / (toughness * area)
        states.append({"increment": int(rows[i]["number"]), "stress_ratio": stresses[i],
                       "opening_ratio": opening, "energy_ratio": energy,
                       "opening_error": abs(opening - target), "energy_error": abs(energy - target)})
    others = {key: max(float(rows[i][f"crack_energy_{key}"]) / float(rows[i][energy_key]) for i in selected)
              for key in "fns" if field is not None and key != field}
    return {"peak_stress_ratio": stresses[peak], "peak_increment": int(rows[peak]["number"]),
            "critical_opening": critical, "last_stress_ratio": stresses[-1],
            "largest_opening_error": max(state["opening_error"] for state in states),
            "largest_energy_error": max(state["energy_error"] for state in states),
            "other_fields_energy_ratio": others, "states": states}
