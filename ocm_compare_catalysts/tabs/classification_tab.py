"""Classification tab: threshold label, SVM or logistic regression, test metrics."""
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Select, Slider
from bokeh.plotting import figure

from engine.features import DEFAULT_FEATURES
from engine.classification import train_classifier
from ._helpers import status_div, set_status


def classification_tab_layout(frame, storage):
    """Build the Classification tab.

    Returns (layout, actions); actions['train'] fits inline and stores the classifier.
    """
    threshold = Slider(start=1, end=40, value=15, step=1, title="C2 threshold (%)", width=300)
    classifier = Select(title="Classifier", value="svm",
                        options=["svm", "logistic_regression"], width=300)
    kernel = Select(title="SVM kernel", value="rbf", options=["linear", "rbf", "poly"], width=300)
    svm_c = Slider(start=-2, end=2, value=0, step=0.1, title="SVM C (log10 scale)", width=300)
    split = Select(title="Split", value="random", options=["random", "by_catalyst"], width=300)
    seed = Slider(start=0, end=9999, value=42, step=1, title="Seed", width=300)
    test_fraction = Slider(start=0.1, end=0.5, value=0.2, step=0.05,
                           title="Test fraction", width=300)
    button = Button(label="Train", button_type="primary", width=300)
    status = status_div("")

    cm_src = ColumnDataSource(data=dict(x=[], y=[], count=[], label=[]))
    cm = figure(height=360, width=420, title="Confusion matrix (test)",
                x_range=["low", "high"], y_range=["high", "low"], tools="hover,save",
                tooltips=[("actual/predicted", "@y / @x"), ("count", "@count")])
    cm.rect(x="x", y="y", width=1, height=1, source=cm_src, fill_color="#90cdf4",
            line_color="white")
    cm.text(x="x", y="y", text="label", source=cm_src, text_align="center",
            text_baseline="middle")
    cm.xaxis.axis_label = "predicted class"
    cm.yaxis.axis_label = "actual class"

    met_src = ColumnDataSource(data=dict(metric=[], value=[]))
    met = figure(height=360, width=420, title="Test metrics",
                 x_range=["accuracy", "precision", "recall", "F1"], y_range=(0, 1),
                 tools="save")
    met.vbar(x="metric", top="value", width=0.6, source=met_src, color="#2f855a")

    def refresh():
        try:
            res = train_classifier(frame, list(DEFAULT_FEATURES), float(threshold.value),
                                   classifier.value, kernel.value,
                                   float(10 ** svm_c.value), int(seed.value),
                                   float(test_fraction.value), split.value)
        except ValueError as exc:
            set_status(status, str(exc), ok=False)
            return
        storage["latest_classifier"] = res
        set_status(status, f"Trained {res.classifier} ({res.split} split) on "
                           f"{res.n_train_used} train rows; {res.n_test} test rows.")
        labels, xs, ys, counts, texts = [], [], [], [], []
        names = ["low", "high"]
        for i, actual in enumerate(names):
            for j, pred in enumerate(names):
                xs.append(pred)
                ys.append(actual)
                counts.append(int(res.confusion[i, j]))
                texts.append(str(int(res.confusion[i, j])))
        cm_src.data = dict(x=xs, y=ys, count=counts, label=texts)
        met_src.data = dict(metric=["accuracy", "precision", "recall", "F1"],
                            value=[res.accuracy, res.precision, res.recall, res.f1])

    button.on_click(lambda: refresh())
    controls = column(threshold, classifier, kernel, svm_c, split, seed, test_fraction,
                      button, status, width=320)
    layout = row(controls, row(cm, met), sizing_mode="stretch_width")
    return layout, {"train": refresh}
