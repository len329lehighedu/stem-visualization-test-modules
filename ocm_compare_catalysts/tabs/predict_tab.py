"""Predict tab: operating-condition sliders and a prediction from the latest models."""
from bokeh.layouts import column, row
from bokeh.models import Button, Slider

from engine.predict import predict_c2
from ._helpers import status_div, set_status


def predict_tab_layout(frame, storage):
    """Build the Predict tab.

    Returns (layout, actions); actions['predict'] reads the latest models.
    """
    temp = Slider(start=float(frame["Temp"].min()), end=float(frame["Temp"].max()),
                  value=800, step=1, title="Temperature (C)", width=300)
    total = Slider(start=float(frame["Total_flow"].min()),
                   end=float(frame["Total_flow"].max()), value=100, step=1,
                   title="Total flow (sccm)", width=300)
    ar = Slider(start=float(frame["Ar_flow"].min()), end=float(frame["Ar_flow"].max()),
                value=10, step=0.5, title="Ar flow (sccm)", width=300)
    ch4 = Slider(start=float(frame["CH4_flow"].min()), end=float(frame["CH4_flow"].max()),
                 value=40, step=0.5, title="CH4 flow (sccm)", width=300)
    o2 = Slider(start=float(frame["O2_flow"].min()), end=float(frame["O2_flow"].max()),
                value=20, step=0.5, title="O2 flow (sccm)", width=300)
    ct = Slider(start=float(frame["CT"].min()), end=float(frame["CT"].max()), value=5,
                step=0.1, title="Contact time (s)", width=300)
    ch4_o2 = Slider(start=float(frame["CH4/O2"].min()), end=float(frame["CH4/O2"].max()),
                    value=2, step=0.1, title="CH4/O2 ratio", width=300)
    button = Button(label="Predict", button_type="primary", width=300)
    out = status_div("Train a regression model first.")

    def predict():
        inputs = {"Temp": temp.value, "Total_flow": total.value, "Ar_flow": ar.value,
                  "CH4_flow": ch4.value, "O2_flow": o2.value, "CT": ct.value,
                  "CH4/O2": ch4_o2.value}
        try:
            c2, label = predict_c2(storage.get("latest_regression"),
                                   storage.get("latest_classifier"), inputs, frame=frame)
        except ValueError as exc:
            set_status(out, str(exc), ok=False)
            return
        set_status(out, f"Predicted C2y {c2:.2f}; class: {label}.")

    button.on_click(lambda: predict())
    controls = column(temp, total, ar, ch4, o2, ct, ch4_o2, button, out, width=320)
    return row(controls, sizing_mode="stretch_width"), {"predict": predict}
