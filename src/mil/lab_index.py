"""The reference models, described without importing torch."""

REFERENCES = [
    {"name": "modadd", "title": "Addition modulo a prime",
     "known": "The algorithm lives in a few Fourier frequencies of the token embedding; inputs reach `=` through attention and the MLP forms the sum.",
     "use_for": ["weights analysis", "probes and interchange", "patching by position and component"], "trains_in": "about 80 s on two CPU cores"},
    {"name": "induction", "title": "Continuing a repeated sequence",
     "known": "A two-layer attention circuit: layer 0 writes each position's preceding token into it, layer 1 attends from the repeated token to the position after its first occurrence and copies.",
     "use_for": ["activation and attribution patching", "attention motifs", "single against joint ablation", "composition from weights"], "trains_in": "about 30 s"},
    {"name": "belief", "title": "Predicting a coin of unknown bias",
     "known": "The best prediction is Bayesian, so the posterior log-odds must be carried; its exact value is known on every sequence.",
     "use_for": ["probes against a known internal quantity", "decoder direction against used direction", "steering dose and response", "readability of an outcome step by step"], "trains_in": "about 75 s"},
    {"name": "superposition", "title": "More features than dimensions",
     "known": "40 feature directions in 10 dimensions, each the column of one weight matrix.",
     "use_for": ["sparse dictionaries scored against known directions"], "trains_in": "about 15 s"},
]
