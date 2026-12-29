"""Next experiment tab: proposes five unmeasured conditions per catalyst, exploit vs explore."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import ColumnDataSource, Button, Select, Slider, DataTable, TableColumn, LinearColorMapper, Div
from bokeh.plotting import figure

from module_theme import (control_panel, draw_points, facts_table, ok, error, section_label,
                          status_div, tab_layout, COLORS)
from engine import proposals as pr
from engine import check_datafile as cd

TAB = {"title": "Next experiment", "order": 6}
SEED = 0
SHADES = ["#ffffff", "#dfe9f3", "#9db9d6", "#4f7aa6"]  # uncertainty bins, low to high
PROMPT_OPTIONS = ["choose the best expected yield (exploit)",
                  "explore where the model is unsure",
                  "they teach the same amount"]
UNITS = {"Temp": "Temp (degC)", "CH4/O2": "CH4/O2 (ratio)", "CT": "CT (s)"}


def next_experiment_tab_layout(engine, storage):
    """Build the Next experiment tab. Returns (layout, actions).

    Reads the forest and split of the last Train run from storage. If no run
    exists yet, the default forest is trained here so the first press shows proposals.
    Candidate pools and scores are cached per run, catalyst and seed.
    """
    df, _ = engine.data()
    catalysts = sorted(df[cd.NAME].astype(str).unique())
    cat_select = Select(title="Catalyst", value=catalysts[0], options=catalysts)
    weight = Slider(title="Explore weight (0 = expected yield, 1 = uncertain)",
                    start=0, end=1, value=0.5, step=0.05)
    status = status_div()
    refresh_btn = Button(label="Propose experiments", button_type="primary")

    measured_src = ColumnDataSource({"x": [], "y": []})
    proposal_src = ColumnDataSource({"x": [], "y": [], "n": []})
    shade_src = ColumnDataSource({"image": [], "x": [], "y": [], "dw": [], "dh": []})
    map_fig = figure(title="Condition map", sizing_mode="stretch_width", height=460,
                     x_axis_label="temperature (degC)", y_axis_label="gas ratio (CH4/O2)")
    map_fig.image(image="image", x="x", y="y", dw="dw", dh="dh", source=shade_src,
                  color_mapper=LinearColorMapper(palette=SHADES, low=0, high=len(SHADES) - 1),
                  level="image")
    draw_points(map_fig, measured_src, "x", "y", "data", label="measured")
    map_fig.scatter(x="x", y="y", source=proposal_src, size=16, color=COLORS["prediction"],
                    line_color="white", legend_label="proposals")
    map_fig.text(x="x", y="y", text="n", source=proposal_src, text_color="white",
                 text_align="center", text_baseline="middle", text_font_size="11px")

    cols = [TableColumn(field="rank", title="#", width=40),
            TableColumn(field="temp", title="Temp (degC)"),
            TableColumn(field="ratio", title="CH4/O2"),
            TableColumn(field="mu", title="pred. C2y (%)"),
            TableColumn(field="sigma", title="sigma"),
            TableColumn(field="distance", title="dist. to measured")]
    empty_rows = {"rank": [], "temp": [], "ratio": [], "mu": [], "sigma": [], "distance": []}
    exploit_src = ColumnDataSource(dict(empty_rows))
    explore_src = ColumnDataSource(dict(empty_rows))
    blend_src = ColumnDataSource(dict(empty_rows))

    def make_table(src):
        return DataTable(source=src, columns=cols, height=220, sizing_mode="stretch_width")

    exploit_table, explore_table, blend_table = make_table(exploit_src), make_table(explore_src), make_table(blend_src)
    blend_mean = facts_table({"mean distance: exploit": "not computed",
                              "mean distance: explore": "not computed",
                              "mean distance: blended": "not computed"})

    # Held-out real experiments matched to each proposal (F5).
    held_cols = [TableColumn(field="rank", title="#", width=40),
                 TableColumn(field="proposal_mu", title="pred. C2y (%)"),
                 TableColumn(field="real_yield", title="real C2y (%)"),
                 TableColumn(field="real_pred", title="forest pred. (%)"),
                 TableColumn(field="abs_error", title="abs. error (%)"),
                 TableColumn(field="distance", title="dist. to run")]
    held_src = ColumnDataSource({"rank": [], "proposal_mu": [], "real_yield": [],
                                 "real_pred": [], "abs_error": [], "distance": []})
    held_table = DataTable(source=held_src, columns=held_cols, height=220, sizing_mode="stretch_width")

    # Student prompt: answer before the held-out check is revealed.
    prompt_text = Div(text="<p><b>Before the check:</b> which strategy do you think teaches you more per experiment?</p>",
                      sizing_mode="stretch_width")
    prompt_select = Select(title="Your answer", value=PROMPT_OPTIONS[0], options=PROMPT_OPTIONS)
    prompt_feedback = status_div()
    check_gate = Div(text="<p>Answer the question above to reveal the held-out check.</p>",
                     sizing_mode="stretch_width")
    answered = {"done": False}
    defaults = {"run": None}  # the forest this tab trained itself when the Train tab had not run

    reveal_src = ColumnDataSource({"group": ["high sigma", "low sigma"], "mae": [0.0, 0.0],
                                   "label": ["", ""]})
    reveal_fig = figure(title="Held-out check: MAE by tree spread", sizing_mode="stretch_width",
                        height=300, x_range=["high sigma", "low sigma"],
                        y_range=(0, 1), y_axis_label="MAE on held-out runs (% C2 yield)")
    reveal_fig.vbar(x="group", top="mae", width=0.5, source=reveal_src, color=COLORS["data"])
    reveal_labels = ColumnDataSource({"group": ["high sigma", "low sigma"], "mae": [0.0, 0.0],
                                      "text": ["", ""]})
    reveal_fig.text(x="group", y="mae", text="text", source=reveal_labels,
                    text_align="center", text_baseline="bottom", text_font_size="12px")
    scatter_src = ColumnDataSource({"sigma": [], "err": []})
    scatter_fig = figure(title="Tree spread against absolute error (held-out rows)", sizing_mode="stretch_width",
                         height=300, x_axis_label="tree spread sigma (% C2 yield)",
                         y_axis_label="absolute error (% C2 yield)")
    scatter_fig.scatter(x="sigma", y="err", source=scatter_src, color=COLORS["data"], size=6)
    reveal_text = status_div()
    reveal_facts = facts_table({"held-out rows": "not computed"})
    reveal_block = column(reveal_fig, scatter_fig, section_label("Your five proposals against real held-out runs"),
                          held_table, reveal_facts, reveal_text, sizing_mode="stretch_width",
                          visible=False)

    def run_ready():
        run = storage.get("run")
        if run is None or "fit" not in run:
            return None
        return run

    def ensure_run():
        """Train the default forest when the Train tab has not run yet."""
        if run_ready() is not None:
            return run_ready()
        # Store the full comparison, as the Train tab does, so the Train tab can
        # show its scores and explanation whichever tab ran first.
        try:
            comparison = engine.compare_splits(
                engine.default_inputs(), False,
                (float(df["Temp"].min()), float(df["Temp"].max())), None,
                0.2, 100, 12, SEED)
        except ValueError as err:
            status.text = error(str(err))
            return None
        storage["comparison"] = comparison
        storage["run"] = comparison["by_catalyst"]
        defaults["run"] = storage["run"]
        return storage["run"]

    def scores_for(run, catalyst):
        key = ("next_scores", id(run), catalyst, SEED)
        cache = storage.setdefault("next_cache", {})
        if key not in cache:
            train_rows = run["frame"].iloc[run["split"]["train"]].reset_index(drop=True)
            info = pr.build_candidates(train_rows, catalyst, SEED, run["inputs"])
            scored = pr.score_candidates(run["fit"]["model"], run["fit"]["imputer"],
                                         info["candidates"])
            grid_scored = pr.score_candidates(run["fit"]["model"], run["fit"]["imputer"],
                                              info["grid"])
            cache.clear()
            cache[key] = (info, scored, grid_scored)
        return cache[key]

    def draw_map(info, grid_scored, proposals):
        gx, gy = info["grid_axes"]
        sig = grid_scored["sigma"].to_numpy(float).reshape(len(gy), len(gx))
        if np.ptp(sig) > 0:
            norm = (sig - sig.min()) / np.ptp(sig)
        else:
            norm = np.zeros_like(sig)
        bins = np.minimum((norm * (len(SHADES) - 0.001)).astype(int), len(SHADES) - 1)
        m = info["measured"]
        if len(info["varied"]) >= 2:
            x0, y0 = gx[0], gy[0]
            dw, dh = gx[-1] - gx[0], gy[-1] - gy[0]
            shade_src.data = {"image": [bins.astype(np.uint32)], "x": [x0], "y": [y0],
                              "dw": [dw if dw else 1.0], "dh": [dh if dh else 1.0]}
            xname, yname = info["varied"][0], info["varied"][1]
            map_fig.xaxis.axis_label = UNITS.get(xname, xname)
            map_fig.yaxis.axis_label = UNITS.get(yname, yname)
            measured_src.data = {"x": m[:, 0], "y": m[:, 1]}
            entries = proposals["entries"]
            proposal_src.data = {"x": [e[xname] for e in entries],
                                 "y": [e[yname] for e in entries],
                                 "n": [str(i + 1) for i in range(len(entries))]}
        else:
            xname = info["varied"][0]
            map_fig.xaxis.axis_label = UNITS.get(xname, xname)
            map_fig.yaxis.axis_label = "none"
            shade_src.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            measured_src.data = {"x": m[:, 0], "y": np.zeros(len(m))}
            proposal_src.data = {"x": [], "y": [], "n": []}
        map_fig.title.text = f"Condition map for {info['catalyst']}"

    def fill_table(src, entries):
        src.data = {"rank": [str(i + 1) for i in range(len(entries))],
                    "temp": [round(e.get("Temp", float("nan")), 1) for e in entries],
                    "ratio": [round(e.get("CH4/O2", float("nan")), 2) for e in entries],
                    "mu": [round(e["mu"], 2) for e in entries],
                    "sigma": [round(e["sigma"], 3) for e in entries],
                    "distance": [round(e["distance"], 3) for e in entries]}

    def propose():
        run = ensure_run()
        if run is None:
            status.text = error("Train a forest first.")
            return
        catalyst = cat_select.value
        try:
            info, scored, grid_scored = scores_for(run, catalyst)
        except ValueError as err:
            status.text = error(str(err))
            for src in (exploit_src, explore_src, blend_src):
                src.data = dict(empty_rows)
            return
        proposals = pr.rank_proposals(scored, weight.value, info)
        fill_table(exploit_src, proposals["exploit"]["entries"])
        fill_table(explore_src, proposals["explore"]["entries"])
        fill_table(blend_src, proposals["blended"]["entries"])
        blend_mean.source.data = {"name": ["mean distance: exploit", "mean distance: explore",
                                           "mean distance: blended"],
                                  "value": [f"{proposals[k]['mean_distance']:.3f}"
                                            for k in ("exploit", "explore", "blended")]}
        draw_map(info, grid_scored, proposals["blended"])
        note = ("No Train run yet: the default forest was trained here (seed 0). "
                if run is defaults["run"] else "")
        status.text = ok(f"{note}Proposed five experiments for {catalyst} at explore weight {weight.value:.2f}.")

    def answer_prompt():
        """Record the student's answer and reveal the held-out check."""
        answered["done"] = True
        prompt_feedback.text = ok(f"You answered: {prompt_select.value}. The held-out check is below.")
        check_gate.text = "<p>The held-out check is shown below.</p>"
        reveal_block.visible = True
        reveal()

    def reveal():
        run = ensure_run()
        if run is None:
            reveal_text.text = error("Train a forest first.")
            return
        catalyst = cat_select.value
        train_rows = run["frame"].iloc[run["split"]["train"]].reset_index(drop=True)
        test_rows = run["frame"].iloc[run["split"]["test"]].reset_index(drop=True)
        held_out = int((test_rows[cd.NAME].astype(str) == str(catalyst)).sum())
        if held_out < 5 and run.get("split_method") == "by_catalyst":
            reveal_text.text = error(
                f"The held-out check needs the random split: under split by catalyst, "
                f"{catalyst} has no held-out rows. Choose the random split in the Train tab.")
            reveal_facts.source.data = {"name": ["held-out rows"], "value": [str(held_out)]}
            held_src.data = {k: [] for k in held_src.data}
            return
        res = pr.uncertainty_reveal(run["fit"]["model"], run["fit"]["imputer"], test_rows,
                                    train_rows, run["inputs"], catalyst)
        if "message" in res:
            reveal_text.text = error(res["message"])
            reveal_facts.source.data = {"name": ["held-out rows"], "value": [str(res["message"])]}
            held_src.data = {k: [] for k in held_src.data}
            return
        top = max(res["mae_high_sigma"], res["mae_low_sigma"], 1e-9) * 1.25
        reveal_fig.y_range.end = top
        mae_vals = [res["mae_high_sigma"], res["mae_low_sigma"]]
        n_high = int(np.sum(res["sigma"] >= np.quantile(res["sigma"], 2 / 3)))
        n_low = int(np.sum(res["sigma"] <= np.quantile(res["sigma"], 1 / 3)))
        reveal_src.data = {"group": ["high sigma", "low sigma"], "mae": mae_vals,
                           "label": [f"{mae_vals[0]:.2f} (n={n_high})", f"{mae_vals[1]:.2f} (n={n_low})"]}
        reveal_labels.data = {"group": ["high sigma", "low sigma"], "mae": mae_vals,
                              "text": [f"{mae_vals[0]:.2f} % (n={n_high})", f"{mae_vals[1]:.2f} % (n={n_low})"]}
        scatter_src.data = {"sigma": res["sigma"], "err": res["abs_error"]}
        reveal_facts.source.data = {"name": ["held-out rows", "correlation sigma vs error",
                                             "far rows with error above low-sigma MAE"],
                                    "value": [str(res["n"]), f"{res['correlation']:.3f}",
                                              f"{res['far_share_above_low_mae']:.3f}"]}
        try:
            info, scored, _ = scores_for(run, catalyst)
        except ValueError as err:
            reveal_text.text = error(str(err))
            held_src.data = {k: [] for k in held_src.data}
            return
        proposals = pr.rank_proposals(scored, weight.value, info)
        matched = pr.match_held_out(proposals["blended"]["entries"], run["fit"]["model"],
                                    run["fit"]["imputer"], test_rows, info["varied"],
                                    info["ranges"], run["inputs"], catalyst)
        if matched:
            held_src.data = {"rank": [str(m["rank"]) for m in matched],
                             "proposal_mu": [round(m["proposal_mu"], 2) for m in matched],
                             "real_yield": [round(m["real_yield"], 2) for m in matched],
                             "real_pred": [round(m["real_pred"], 2) for m in matched],
                             "abs_error": [round(m["abs_error"], 2) for m in matched],
                             "distance": [round(m["distance"], 3) for m in matched]}
        else:
            held_src.data = {k: [] for k in held_src.data}
        reveal_text.text = ok("Held-out check updated (real data: displayed only).")

    def refresh():
        propose()
        if answered["done"]:
            reveal()

    def on_weight_change():
        propose()
        if answered["done"]:
            reveal()

    cat_select.on_change("value", lambda attr, old, new: refresh())
    weight.on_change("value", lambda attr, old, new: on_weight_change())
    refresh_btn.on_click(refresh)
    prompt_btn = Button(label="Show the held-out check", button_type="default")
    prompt_btn.on_click(answer_prompt)
    refresh()
    panel = control_panel(("Choose", [cat_select, weight, refresh_btn, status]))
    lists = column(
        row(column(section_label("Exploit: highest predicted yield"), exploit_table, sizing_mode="stretch_width"),
            column(section_label("Explore: most uncertain"), explore_table, sizing_mode="stretch_width"),
            sizing_mode="stretch_width", spacing=16),
        section_label("Blended by the explore weight"), blend_table, blend_mean,
        sizing_mode="stretch_width", spacing=8)
    prompt_block = column(prompt_text, prompt_select, prompt_btn, prompt_feedback,
                          sizing_mode="stretch_width")
    check = column(prompt_block, check_gate, reveal_block, sizing_mode="stretch_width")
    layout = tab_layout(panel, map_fig, lists, check,
                        intro="Pick a catalyst. The forest from the Train tab proposes five conditions nobody has measured. Move the slider to blend expected yield with uncertainty, and compare which experiments each strategy would teach you.")
    return layout, {"propose": propose, "reveal": reveal, "refresh": refresh,
                    "answer": answer_prompt, "weight": on_weight_change}
