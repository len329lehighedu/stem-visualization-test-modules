"""Facade used by the tabs: validation, curves, indicators, mystery runs and overlays."""
from engine import check_datafile, curve as curve_mod, indicator as ind_mod, mystery
from engine.equilibrium import solve_ph

OVERLAY_LIMIT = 5


class Engine:
    """Stateless facade; per-session state lives in the tabs' storage dict."""

    def validate(self, params):
        """Return a list of readable error messages (empty when valid)."""
        return check_datafile.validate_params(params)

    def curve(self, params):
        """Curve dict for valid params; raises ValueError with a readable message."""
        errors = self.validate(params)
        if errors:
            raise ValueError(" ".join(errors))
        return curve_mod.build_curve(params)

    def ph_at_volume(self, params, volume_ml):
        """Direct pH at one volume (no cache lookup), for checks."""
        p = params
        k = 1.0 if p["acid_type"] == "strong" else 10.0 ** (-float(p["pka"]))
        return solve_ph(p["analyte_kind"], p["acid_type"], k, float(p["analyte_conc"]),
                        float(p["analyte_volume_ml"]), float(p["titrant_conc"]), float(volume_ml))

    def indicator_error(self, params, indicator):
        """Indicator endpoint information for the current curve."""
        c = self.curve(params)
        return ind_mod.endpoint_and_band(c, indicator)

    def mystery_new(self, seed):
        """Start a hidden run; returns run_id, volumes and noisy pH readings."""
        return mystery.new_run(seed)

    def mystery_estimate(self, run_id):
        """V_eq and implied concentration from the readings."""
        return mystery.estimate_veq(run_id)

    def mystery_submit(self, run_id, guess):
        """Reveal the truth and the relative error."""
        return mystery.submit(run_id, guess)

    def overlay_add(self, store, params):
        """Append a scenario to an overlay list, capped at OVERLAY_LIMIT."""
        items = store.setdefault("overlays", [])
        if len(items) >= OVERLAY_LIMIT:
            raise ValueError("At most %d scenarios can be overlaid." % OVERLAY_LIMIT)
        items.append(dict(params))
        return items

    def overlay_list(self, store):
        """Stored overlay scenarios."""
        return list(store.get("overlays", []))

    def example(self, name):
        """Bundled example DataFrame."""
        from engine.examples import load_example
        return load_example(name)
