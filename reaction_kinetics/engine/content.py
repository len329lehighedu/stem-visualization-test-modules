"""Static teaching text: predict-then-reveal items, self-check questions and the mistakes panel."""

PREDICT_ITEMS = [
    {"prompt": "Before you look: for a decay with constant half-life, which linearized plot will be straight?",
     "reveal": "ln[A] against t is straight for first order, because ln[A] = ln[A]0 - kt."},
    {"prompt": "Before you look: which plot straightens for a second-order decay?",
     "reveal": "1/[A] against t, since 1/[A] = 1/[A]0 + kt."},
]

QUESTIONS = [
    {"q": "Why does the straight plot reveal the order?",
     "a": "Each integrated rate law becomes a line in exactly one linearization, so only that plot is straight."},
    {"q": "Why is first-order half-life independent of concentration?",
     "a": "ln[A] falls by the same amount each unit time whatever [A] is, so the time to halve is ln2/k."},
    {"q": "Why can R-squared alone mislead with noisy data?",
     "a": "Noise pulls the three R-squared values together, and ln[A] and 1/[A] amplify errors at low [A], so compare residual patterns too."},
    {"q": "What does the slope of ln k against 1/T give, and in what units?",
     "a": "Slope = -Ea/R, so Ea = -slope x R with R = 8.314 J/(mol K); the result is in J/mol."},
    {"q": "Why does the same numeric k mean different things for different orders?",
     "a": "k has units mol^(1-n) L^(n-1) s^-1, so its unit changes with the order n."},
    {"q": "Predict which plot straightens for a given decay before you look.",
     "a": "Use the order rule: zero [A], first ln[A], second 1/[A]; then check the Linearize tab."},
]

MISTAKES = [
    "Equal slopes do not imply equal orders: the same numeric slope can come from different orders.",
    "Slope units differ between orders: zero order gives mol/(L s), first order 1/s, second order L/(mol s).",
    "A high R-squared on one plot does not prove the order if the other plots are also close with noise.",
]

STATUS_NOISE_WARNING = "Warning: the best and second-best R-squared differ by under 0.01, so the order is hard to tell."
